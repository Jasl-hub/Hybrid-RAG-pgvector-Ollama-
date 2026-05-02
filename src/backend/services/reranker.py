"""
Cross-Encoder Reranker
======================
Uses a cross-encoder model to rerank retrieved chunks by true query-passage relevance.
This is a second stage after hybrid search (RRF) — it scores each (query, passage) pair
directly, producing much more accurate relevance scores than bi-encoder similarity.
"""

import asyncio
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor

from sentence_transformers import CrossEncoder
from src.backend.core.config import ROOT_DIR

#cross-encoder-ms-marco-MiniLM-L-6-v2
# Small but effective multilingual cross-encoder (~66MB)
CROSS_ENCODER_MODEL = str(ROOT_DIR / "models" / "reranker")


class RerankerService:
    """Reranks retrieved chunks using a cross-encoder model."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1)
        print(f"[Reranker] Loading cross-encoder: {CROSS_ENCODER_MODEL}")
        self.model = CrossEncoder(CROSS_ENCODER_MODEL)
        print(f"[Reranker] Cross-encoder loaded.")

    def _rerank_sync(self, query: str, chunks: List[Dict], top_k: int) -> List[Dict]:
        """Synchronous reranking — runs in thread pool."""
        if not chunks:
            return []

        pairs = [(query, chunk["content"]) for chunk in chunks]
        scores = self.model.predict(pairs)

        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
            chunk["rrf_score"] = chunk.get("score", 0.0)  # preserve original

        reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]

    async def rerank(self, query: str, chunks: List[Dict], top_k: int = 5) -> List[Dict]:
        """Async wrapper — offloads blocking inference to thread pool."""
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self._executor, self._rerank_sync, query, chunks, top_k
        )
        return result


reranker_service = RerankerService()
