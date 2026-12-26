"""FastAPI service for the RBI Rules Assistant RAG system."""

from __future__ import annotations

import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rbi_rag.config import ARTIFACTS_DIR, RBI_DOCUMENTS
from rbi_rag.pipeline import RBIRulesAssistant

app = FastAPI(
    title="RBI Rules Assistant API",
    description="Hybrid RAG (FAISS + BM25 + Reranker) over official RBI Master Directions with paragraph citations and abstention.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=4, max_length=600)
    top_k: int = Field(default=5, ge=1, le=10)
    mode: str = Field(default="hybrid_rerank", pattern="^(bm25|dense|hybrid|hybrid_rerank)$")


@lru_cache(maxsize=1)
def get_assistant() -> RBIRulesAssistant:
    return RBIRulesAssistant()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "rbi-rules-assistant"}


@app.get("/corpus")
def corpus_info() -> dict:
    assistant = get_assistant()
    counts: dict[str, int] = {}
    for c in assistant.chunks:
        counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
    return {
        "total_documents": len(RBI_DOCUMENTS),
        "total_chunks": len(assistant.chunks),
        "embedding_backend": assistant.retriever.embedder.backend_name,
        "documents": RBI_DOCUMENTS,
        "chunks_by_doc": counts,
    }


@app.get("/metrics")
def eval_metrics() -> dict:
    path = ARTIFACTS_DIR / "benchmark_results.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run `python -m rbi_rag.benchmark` first.")
    return json.loads(path.read_text())


@app.post("/query")
def query_rbi(req: QueryRequest) -> dict:
    assistant = get_assistant()
    resp = assistant.query(req.question, top_k=req.top_k, mode=req.mode)  # type: ignore[arg-type]
    return resp.__dict__
