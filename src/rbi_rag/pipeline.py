"""End-to-end RAG pipeline with citation formatting and abstention guardrail."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from rbi_rag.config import DEFAULT_ABSTAIN_THRESHOLD, DEFAULT_TOP_K
from rbi_rag.ingest import RegulatoryChunk, build_corpus, load_corpus, save_corpus
from rbi_rag.llm_client import AnswerGenerator
from rbi_rag.retriever import HybridRetriever, SearchMode

ABSTENTION_MESSAGE = (
    "I cannot answer this question because the indexed RBI Master Directions "
    "(KYC 2016, PPI 2021, IT Outsourcing 2023, IT Governance 2023) do not cover it "
    "with sufficient confidence."
)


@dataclass
class Citation:
    doc_id: str
    short_name: str
    paragraph_num: str
    rerank_score: float
    excerpt: str
    source_url: str


@dataclass
class QueryResponse:
    question: str
    answer: str
    abstained: bool
    top_score: float
    threshold: float
    model: str
    latency_ms: float
    cost_usd: float
    citations: list[dict]


class RBIRulesAssistant:
    def __init__(
        self,
        chunks: list[RegulatoryChunk] | None = None,
        abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD,
        provider: str | None = None,
        embedding_backend: str | None = None,
    ) -> None:
        if chunks is None:
            try:
                chunks = load_corpus()
            except FileNotFoundError:
                chunks = build_corpus()
                save_corpus(chunks)
        self.chunks = chunks
        self.retriever = HybridRetriever(chunks, embedding_backend=embedding_backend)
        self.generator = AnswerGenerator(provider=provider)
        self.abstain_threshold = abstain_threshold

    def query(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        mode: SearchMode = "hybrid_rerank",
    ) -> QueryResponse:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, top_k=top_k, mode=mode)
        top_score = hits[0].rerank_score if hits else 0.0

        # Require meaningful keyword/semantic support so out-of-scope queries abstain cleanly
        if not hits or top_score < self.abstain_threshold:
            return QueryResponse(
                question=question,
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                top_score=round(top_score, 4),
                threshold=self.abstain_threshold,
                model=self.generator.model_name,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                cost_usd=0.0,
                citations=[],
            )

        gen = self.generator.generate(question, hits)
        citations = [
            asdict(
                Citation(
                    doc_id=h.chunk.doc_id,
                    short_name=h.chunk.short_name,
                    paragraph_num=h.chunk.paragraph_num,
                    rerank_score=h.rerank_score,
                    excerpt=h.chunk.text[:260] + ("..." if len(h.chunk.text) > 260 else ""),
                    source_url=h.chunk.source_url,
                )
            )
            for h in hits[:top_k]
        ]
        return QueryResponse(
            question=question,
            answer=gen.answer,
            abstained=False,
            top_score=round(top_score, 4),
            threshold=self.abstain_threshold,
            model=gen.model,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            cost_usd=round(gen.cost_usd, 6),
            citations=citations,
        )
