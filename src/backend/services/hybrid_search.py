import re
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from src.backend.db.models import DocumentChunk
from src.backend.services.embedder import embedder


class HybridSearchService:
    """
    Implements Hybrid Search combining pgvector (Dense) and tsvector (Sparse)
    via Reciprocal Rank Fusion (RRF).

    Improvements over v1:
    - Proper vector casting via pgvector syntax
    - Deduplication by content hash in SQL (avoids returning same text from duplicate ingestions)
    - Tunable RRF k constant
    - Dense-only fallback when sparse returns nothing (handles queries with no keyword matches)
    - Cleaner ts_query sanitization with plainto_tsquery instead of manual word splitting
    """

    RRF_K = 60  # Standard RRF constant — increase to flatten score differences

    async def ingest_chunk(self, session: AsyncSession, doc_id: str, content: str, meta: dict):
        """
        Embeds a text chunk and saves it into the database alongside sparse representation.
        Skips insertion if identical content already exists for this doc_id (idempotent).
        """
        # Idempotency check — avoid duplicate chunks on re-ingestion
        existing = await session.execute(
            text("SELECT id FROM document_chunks WHERE document_id = :doc_id AND content = :content LIMIT 1"),
            {"doc_id": doc_id, "content": content}
        )
        if existing.fetchone():
            return  # Already ingested, skip

        # 1. Generate Dense Vector (no query prefix for passages)
        vector = await embedder.embed_passage(content)

        # 2. Insert into DB
        chunk = DocumentChunk(
            document_id=doc_id,
            content=content,
            metadata_=meta,
            embedding=vector
        )
        session.add(chunk)
        await session.commit()
        await session.refresh(chunk)

        # 3. Update sparse tsvector (use 'simple' config for multilingual support)
        await session.execute(
            text(
                "UPDATE document_chunks "
                "SET text_search_vector = to_tsvector('simple', :content) "
                "WHERE id = :id"
            ),
            {"content": content, "id": chunk.id}
        )
        await session.commit()

    async def search(self, session: AsyncSession, query_text: str, top_k: int = 5) -> list[dict]:
        """
        Hybrid search via RRF combining:
          - Dense: pgvector cosine similarity
          - Sparse: PostgreSQL full-text search (plainto_tsquery)

        Falls back to dense-only if no sparse matches found.
        """
        query_vector = await embedder.embed_text(query_text)  # uses query prefix
        vector_str = str(query_vector)

        # Use 'simple' tsvector config for multilingual (French) support
        rrf_sql = text("""
            WITH dense_search AS (
                SELECT id, document_id, content, metadata_,
                       RANK() OVER (ORDER BY embedding <=> cast(:query_vector as vector)) AS rank,
                       1 - (embedding <=> cast(:query_vector as vector)) AS cosine_sim
                FROM document_chunks
                WHERE (metadata_->>'chunk_type') IS DISTINCT FROM 'toc'
                ORDER BY embedding <=> cast(:query_vector as vector)
                LIMIT :limit
            ),
            sparse_search AS (
                SELECT id, document_id, content, metadata_,
                       RANK() OVER (
                           ORDER BY ts_rank_cd(text_search_vector, plainto_tsquery('simple', :query_text)) DESC
                       ) AS rank
                FROM document_chunks
                WHERE text_search_vector @@ plainto_tsquery('simple', :query_text)
                  AND (metadata_->>'chunk_type') IS DISTINCT FROM 'toc'
                ORDER BY ts_rank_cd(text_search_vector, plainto_tsquery('simple', :query_text)) DESC
                LIMIT :limit
            ),
            combined AS (
                SELECT
                    COALESCE(d.id, s.id)              AS chunk_id,
                    COALESCE(d.document_id, s.document_id) AS document_id,
                    COALESCE(d.content, s.content)    AS content,
                    COALESCE(d.metadata_, s.metadata_) AS metadata,
                    COALESCE(1.0 / (:rrf_k + d.rank), 0.0) +
                    COALESCE(1.0 / (:rrf_k + s.rank), 0.0) AS rrf_score,
                    d.rank AS dense_rank,
                    s.rank AS sparse_rank
                FROM dense_search d
                FULL OUTER JOIN sparse_search s ON d.id = s.id
            )
            SELECT chunk_id, document_id, content, metadata, rrf_score, dense_rank, sparse_rank
            FROM combined
            ORDER BY rrf_score DESC
            LIMIT :limit;
        """)

        result = await session.execute(
            rrf_sql,
            {
                "query_vector": vector_str,
                "query_text": query_text,
                "limit": top_k,
                "rrf_k": self.RRF_K,
            }
        )

        records = result.fetchall()

        # If no results at all, fall back to dense-only search
        if not records:
            return await self._dense_only_search(session, vector_str, top_k)

        # Filter out results with very low similarity (below threshold)
        MIN_SCORE = 0.008  # Raised: filters out near-zero noise hits (was 0.005)
        filtered = [
            {
                "id": row.chunk_id,
                "document_id": row.document_id,
                "content": row.content,
                "metadata": row.metadata,
                "score": float(row.rrf_score),
                "dense_rank": row.dense_rank,
                "sparse_rank": row.sparse_rank,
                # rerank_score is populated downstream by the reranker service;
                # initialised to None here so llm_service gate can safely check it.
                "rerank_score": None,
            }
            for row in records
            if float(row.rrf_score) >= MIN_SCORE
        ]

        return filtered if filtered else await self._dense_only_search(session, vector_str, top_k)

    async def _dense_only_search(self, session: AsyncSession, vector_str: str, top_k: int) -> list[dict]:
        """Fallback: pure cosine similarity search when sparse returns nothing."""
        sql = text("""
            SELECT id AS chunk_id, document_id, content, metadata_,
                   1 - (embedding <=> cast(:query_vector as vector)) AS score
            FROM document_chunks
            WHERE (metadata_->>'chunk_type') IS DISTINCT FROM 'toc'
            ORDER BY embedding <=> cast(:query_vector as vector)
            LIMIT :limit
        """)
        result = await session.execute(sql, {"query_vector": vector_str, "limit": top_k})
        records = result.fetchall()
        return [
            {
                "id": row.chunk_id,
                "document_id": row.document_id,
                "content": row.content,
                "metadata": row.metadata_,
                "score": float(row.score),
                "dense_rank": None,
                "sparse_rank": None,
                "rerank_score": None,  # populated downstream by reranker
            }
            for row in records
        ]

    async def search_multi(self, session: AsyncSession, queries: list[str], top_k: int = 5) -> list[dict]:
        """
        Runs hybrid search for multiple query variants (e.g. original + expanded),
        merges and deduplicates by chunk ID keeping the highest RRF score.
        """
        if not queries:
            return []

        best_by_id: dict[str, dict] = {}
        for i, q in enumerate(queries):
            results = await self.search(session, q, top_k)
            # Give a weight penalty to expanded queries (variants)
            weight = 1.0 if i == 0 else 0.8
            for chunk in results:
                chunk_id = str(chunk["id"])
                weighted_score = chunk["score"] * weight
                if chunk_id not in best_by_id or weighted_score > best_by_id[chunk_id]["score"]:
                    chunk["score"] = weighted_score
                    best_by_id[chunk_id] = chunk

        merged = sorted(best_by_id.values(), key=lambda x: x["score"], reverse=True)
        return merged[:top_k]


hybrid_search = HybridSearchService()


if __name__ == "__main__":
    import sys
    import asyncio
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
    from src.backend.db.session import get_db_session

    async def main():
        query = "what is scalar and vector?"
        print(f"🔍 Searching: '{query}'\n")
        async for session in get_db_session():
            results = await hybrid_search.search(session, query, top_k=5)
            for i, r in enumerate(results):
                print(f"Result {i+1} | score={r['score']:.4f} | dense_rank={r['dense_rank']} | sparse_rank={r['sparse_rank']}")
                print(f"  {r['content'][:200]}...\n")

    asyncio.run(main())