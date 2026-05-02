import asyncio
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List
from pydantic import BaseModel
from pathlib import Path
import hashlib
import os
import traceback
import re

from src.backend.core.config import ROOT_DIR

# ── Absolute tmp directory for uploaded files ─────────────────────────────────
TMP_DIR = ROOT_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
 
CONVERSATIONAL_PATTERNS = [
    r'^(hi|hello|hey|howdy|greetings?)[\s!?.,]*$',
    r'^how are you',
    r'^(thanks?|thank you|thx|ty)[\s!?.,]*$',
    r'^(bye|goodbye|see you|cya)[\s!?.,]*$',
    r'^(yes|no|ok|okay|sure|nope|yep|yup)[\s!?.,]*$',
    r'^what can you do[\s!?.,]*$',
    r'^help[\s!?.,]*$',
    r'^(good morning|good afternoon|good evening|good night)[\s!?.,]*$',
]
 
def is_conversational(message: str) -> bool:
    msg = message.strip().lower()
    return any(re.match(p, msg) for p in CONVERSATIONAL_PATTERNS)

from src.backend.db.session import get_db_session
from src.backend.services.doc_parser import DocParserService
from src.backend.services.hybrid_search import hybrid_search
from src.backend.services.llm_service import llm_service
# from src.backend.services.query_expansion import query_expansion_service
from src.backend.services.reranker import reranker_service

doc_parser = DocParserService()

router = APIRouter()
# 1. Add this at the top of routes.py
processing_status = {}


class ChatMessage(BaseModel):
    role: str
    content: str

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    conversation_history: List[ChatMessage] = []

class SearchResponse(BaseModel):
    results: List[dict]
    generated_answer: str
    expanded_queries: List[str] = []
    source_files: List[str] = []

async def process_document_background(file_path: str, doc_id: str, original_filename: str):
    """
    Background Task to parse via docling and chunk it to the database.
    Runs heavy sync operations in a thread pool to avoid blocking the event loop.
    """
    try:
        processing_status[doc_id] = "Parsing (OCR)..."
        chunks = await asyncio.to_thread(doc_parser.parse_document, file_path, original_filename=original_filename)
        # Filter out TOC chunks before ingestion
        chunks = [c for c in chunks if c.metadata.get("chunk_type") != "toc"]
        print(f"[INFO] Parsed {len(chunks)} content chunks from document {doc_id} ({original_filename})")

        processing_status[doc_id] = "Ingesting..."
        from src.backend.db.session import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            for i, chunk in enumerate(chunks):
                await hybrid_search.ingest_chunk(
                    session=session,
                    doc_id=doc_id,
                    content=chunk.text,
                    meta=chunk.metadata
                )
                print(f"[INFO] Ingested chunk {i+1}/{len(chunks)} for {doc_id}")

        processing_status[doc_id] = "Ready"
        print(f"[INFO] Finished processing document {doc_id}")
    except Exception as e:
        processing_status[doc_id] = f"Error: {e}"
        print(f"[ERROR] Processing {doc_id}: {e}")
        traceback.print_exc()
    finally:
        # Clean up tmp file
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except OSError:
            pass


@router.get("/status/{doc_id}")
async def get_status(doc_id: str):
    return {"status": processing_status.get(doc_id, "Processing...")}


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, session: AsyncSession = Depends(get_db_session)):
    """Delete all chunks for a document from the database."""
    from sqlalchemy import delete
    from src.backend.db.models import DocumentChunk

    result = await session.execute(
        delete(DocumentChunk).where(DocumentChunk.document_id == doc_id)
    )
    await session.commit()
    processing_status.pop(doc_id, None)
    return {"message": f"Deleted {result.rowcount} chunks for document {doc_id}"}


@router.get("/documents")
async def list_documents(session: AsyncSession = Depends(get_db_session)):
    """Return distinct uploaded documents with their filenames and status."""
    from sqlalchemy import distinct, select
    from src.backend.db.models import DocumentChunk

    stmt = select(
        DocumentChunk.document_id,
        DocumentChunk.metadata_["filename"].astext.label("filename")
    ).distinct(DocumentChunk.document_id)
    result = await session.execute(stmt)
    rows = result.all()

    docs = []
    seen = set()
    for row in rows:
        doc_id = row.document_id
        if doc_id in seen:
            continue
        seen.add(doc_id)
        filename = row.filename or doc_id
        status = processing_status.get(doc_id, "Ready")
        docs.append({"doc_id": doc_id, "filename": filename, "status": status})

    return {"documents": docs}

@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Endpoint to upload a document (PDF, DOCX, HTML).
    Uses Docling to extract structure and text, then embeds via background task.
    doc_id = filename_stem + first 8 chars of file content hash
    e.g. "keph203_a1b2c3d4" — human readable + collision safe
    """
    try:
        original_filename = file.filename
        if not original_filename:
            raise HTTPException(status_code=400, detail="No filename provided.")

        file_stem = Path(original_filename).stem  # "keph203.pdf" → "keph203"

        # Read file content to compute hash, then write to tmp
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        file_bytes = await file.read()

        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        file_hash = hashlib.md5(file_bytes).hexdigest()[:8]  # short 8-char hash
        doc_id = f"{file_stem}_{file_hash}"                  # e.g. "keph203_a1b2c3d4"

        tmp_path = str(TMP_DIR / f"{doc_id}_{original_filename}")
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)

        processing_status[doc_id] = "Queued"
        print(f"[UPLOAD] File: {original_filename} → doc_id: {doc_id}")
        print(f"[UPLOAD] Saved to: {tmp_path}")

        background_tasks.add_task(process_document_background, tmp_path, doc_id, original_filename)

        return {"message": "Document uploaded and processing in background.", "doc_id": doc_id}

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Upload failed: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@router.post("/search", response_model=SearchResponse)
async def search_documents(
    request: SearchRequest,
    session: AsyncSession = Depends(get_db_session)
):
    """
    Executes a Hybrid RAG Query using Dense + Sparse similarity via Reciprocal Rank Fusion,
    with Query Expansion: the LLM generates alternative phrasings of the query so that
    all variants are searched in parallel, broadening recall before RRF re-scoring.
    """
    # ── Early exit: conversational / chit-chat — skip RAG entirely ───────────
    if is_conversational(request.query):
        print(f"[INFO] Conversational query detected: '{request.query}' — skipping RAG.")
        answer = await llm_service.generate_direct_response(request.query)
        return {
            "results": [],
            "generated_answer": answer,
            "expanded_queries": [request.query],
            "source_files": [],
        }
    # ─────────────────────────────────────────────────────────────────────────

    # 1. Expand the query into multiple semantic variants
    # queries = await query_expansion_service.expand_query(request.query, n=3)
    queries = [request.query] # For now, skip expansion to simplify debugging

    # 2. Search with all query variants in parallel, merge + deduplicate results
    #    Fetch extra candidates (2x top_k) so the reranker has more to work with
    candidates = await hybrid_search.search_multi(session, queries=queries, top_k=request.top_k * 2)

    # 3. Rerank candidates with cross-encoder for true relevance ordering
    results = await reranker_service.rerank(query=request.query, chunks=candidates, top_k=request.top_k)

    source_filenames = []
    for chunk in results:
        metadata = chunk.get("metadata") if isinstance(chunk, dict) else None
        source = metadata.get("filename", "unknown") if isinstance(metadata, dict) else "unknown"
        if source not in source_filenames:
            source_filenames.append(source)

    # ── DEBUG: Log retrieved chunks that will feed the LLM ──
    print(f"\n{'='*80}")
    print(f"[DEBUG] Query: {request.query}")
    print(f"[DEBUG] Expanded queries: {queries}")
    print(f"[DEBUG] Source files: {', '.join(source_filenames) if source_filenames else 'General Knowledge'}")
    print(f"[DEBUG] Retrieved {len(results)} chunks:")
    for i, chunk in enumerate(results):
        source = chunk.get("metadata", {}).get("filename", "unknown") if isinstance(chunk.get("metadata"), dict) else "unknown"
        page = chunk.get("metadata", {}).get("page_no", "?") if isinstance(chunk.get("metadata"), dict) else "?"
        headings = chunk.get("metadata", {}).get("headings", []) if isinstance(chunk.get("metadata"), dict) else []
        print(f"  [{i+1}] score={chunk['score']:.4f} | rerank={chunk.get('rerank_score', 'N/A')} | dense_rank={chunk.get('dense_rank')} | sparse_rank={chunk.get('sparse_rank')} | source={source} p.{page}")
        if headings:
            print(f"       headings: {headings}")
        print(f"       content: {chunk['content'][:200]}...")
    print(f"{'='*80}\n")

    # 4. Generate Final Answer via Local LLM (with conversation history)
    history_dicts = [msg.model_dump() for msg in request.conversation_history]
    answer = await llm_service.generate_rag_response(
        query=request.query,
        context_chunks=results,
        conversation_history=history_dicts
    )
    print(f"[DEBUG] Answer generated from source files: {', '.join(source_filenames) if source_filenames else 'General Knowledge'}")
    print(f"[DEBUG] Conversation history length: {len(history_dicts)} turns")

    return {
        "results": results,
        "generated_answer": answer,
        "expanded_queries": queries,
        "source_files": source_filenames,
    }