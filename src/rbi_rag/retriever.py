"""Hybrid Retriever: FAISS dense vectors + BM25Okapi + Reciprocal Rank Fusion + Reranker."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rbi_rag.ingest import RegulatoryChunk

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what",
    "when", "where", "which", "who", "whom", "how", "why", "does", "did", "can", "may",
    "should", "must", "shall", "into", "onto", "upon", "about", "under", "over", "after",
    "before", "between", "their", "there", "have", "has", "had", "been", "being", "will",
    "would", "could", "also", "such", "than", "then", "not", "but", "all", "any", "each",
    "other", "some", "more", "most", "only", "per", "its", "his", "her", "our", "your",
    "rbi", "directions", "master", "direction", "reserve", "bank", "india", "rule", "rules",
}

SearchMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


def tokenize(text: str, remove_stop: bool = True) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if remove_stop:
        return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return [t for t in tokens if len(t) > 1]


@dataclass
class RetrievalHit:
    chunk: RegulatoryChunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    rerank_score: float


class DenseEmbedder:
    """Uses SentenceTransformers when enabled & available, else fast SVD/LSA dense embeddings."""

    def __init__(self, backend: str | None = None, dim: int = 256) -> None:
        requested = (backend or os.getenv("EMBEDDING_BACKEND", "auto")).lower()
        self.backend_name = "tfidf_svd_256"
        self._st_model = None
        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self.dim = dim

        if requested in {"st", "sentence_transformers"}:
            from sentence_transformers import SentenceTransformer
            model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
            self._st_model = SentenceTransformer(model_name)
            self.backend_name = model_name

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        if self._st_model is not None:
            vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)

        self._tfidf = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=20_000,
        )
        sparse_mat = self._tfidf.fit_transform(texts)
        n_comp = min(self.dim, max(8, min(sparse_mat.shape) - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = self._svd.fit_transform(sparse_mat)
        return normalize(dense, norm="l2").astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if self._st_model is not None:
            vec = self._st_model.encode([query], normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vec, dtype=np.float32)
        assert self._tfidf is not None and self._svd is not None
        sparse_q = self._tfidf.transform([query])
        dense_q = self._svd.transform(sparse_q)
        return normalize(dense_q, norm="l2").astype(np.float32)


class HybridRetriever:
    """Combines BM25 keyword search and FAISS dense vector search via RRF + lexical-phrase reranker."""

    def __init__(self, chunks: list[RegulatoryChunk], embedding_backend: str | None = None) -> None:
        self.chunks = chunks
        corpus_texts = [f"{c.short_name}. {c.text}" for c in chunks]

        # 1. BM25 index
        tokenized_corpus = [tokenize(t) for t in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. FAISS dense index (IndexFlatIP over L2-normalized vectors = cosine similarity)
        self.embedder = DenseEmbedder(backend=embedding_backend)
        self.embeddings = self.embedder.fit_transform(corpus_texts)
        self.faiss_index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.faiss_index.add(self.embeddings)

        # Precompute lowercase text & token sets for fast reranking
        self._chunk_lower = [c.text.lower() for c in chunks]
        self._chunk_tok_sets = [set(tokenize(t)) for t in corpus_texts]

    def _bm25_top(self, query: str, pool: int) -> list[tuple[int, float]]:
        q_toks = tokenize(query)
        if not q_toks:
            return []
        scores = self.bm25.get_scores(q_toks)
        order = np.argsort(scores)[::-1][:pool]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _dense_top(self, query: str, pool: int) -> list[tuple[int, float]]:
        q_vec = self.embedder.encode_query(query)
        scores, idxs = self.faiss_index.search(q_vec, min(pool, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]

    def _rerank_score(
        self,
        query: str,
        q_toks: list[str],
        q_bigrams: set[str],
        doc_idx: int,
        dense_sim: float,
        bm25_norm: float,
    ) -> float:
        tok_set = self._chunk_tok_sets[doc_idx]
        text_low = self._chunk_lower[doc_idx]

        # Token recall (fraction of substantive query terms matched)
        overlap = sum(1 for t in q_toks if t in tok_set) / max(len(q_toks), 1)
        # Prefix/stem matching boost for regulatory variants (e.g. outsourc*, govern*, verif*)
        stem_hits = sum(
            1 for t in q_toks if len(t) >= 5 and t[:5] in text_low
        ) / max(len(q_toks), 1)
        # Exact bigram phrase match bonus
        bigram_hits = (
            sum(1 for bg in q_bigrams if bg in text_low) / max(len(q_bigrams), 1)
            if q_bigrams
            else 0.0
        )
        # Exact section/paragraph citation match bonus
        para_bonus = 0.0
        if self.chunks[doc_idx].paragraph_num.lower() in query.lower():
            para_bonus = 0.15

        return float(
            0.34 * overlap
            + 0.16 * stem_hits
            + 0.20 * bigram_hits
            + 0.18 * max(0.0, dense_sim)
            + 0.12 * bm25_norm
            + para_bonus
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid_rerank",
        pool_size: int = 30,
        rrf_k: int = 60,
    ) -> list[RetrievalHit]:
        bm25_list = self._bm25_top(query, pool_size) if mode != "dense" else []
        dense_list = self._dense_top(query, pool_size) if mode != "bm25" else []

        bm25_ranks = {idx: r + 1 for r, (idx, _) in enumerate(bm25_list)}
        bm25_scores = dict(bm25_list)
        max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0

        dense_ranks = {idx: r + 1 for r, (idx, _) in enumerate(dense_list)}
        dense_scores = dict(dense_list)

        if mode == "bm25":
            return [
                RetrievalHit(
                    chunk=self.chunks[idx],
                    score=round(sc / max(max_bm25, 1e-6), 4),
                    bm25_rank=r + 1,
                    dense_rank=None,
                    rerank_score=round(sc / max(max_bm25, 1e-6), 4),
                )
                for r, (idx, sc) in enumerate(bm25_list[:top_k])
            ]

        if mode == "dense":
            return [
                RetrievalHit(
                    chunk=self.chunks[idx],
                    score=round(sc, 4),
                    bm25_rank=None,
                    dense_rank=r + 1,
                    rerank_score=round(sc, 4),
                )
                for r, (idx, sc) in enumerate(dense_list[:top_k])
            ]

        # Reciprocal Rank Fusion
        candidates = set(bm25_ranks.keys()) | set(dense_ranks.keys())
        rrf_scores: dict[int, float] = {}
        for idx in candidates:
            s = 0.0
            if idx in bm25_ranks:
                s += 1.0 / (rrf_k + bm25_ranks[idx])
            if idx in dense_ranks:
                s += 1.0 / (rrf_k + dense_ranks[idx])
            rrf_scores[idx] = s

        ranked_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:pool_size]

        if mode == "hybrid":
            return [
                RetrievalHit(
                    chunk=self.chunks[idx],
                    score=round(sc, 4),
                    bm25_rank=bm25_ranks.get(idx),
                    dense_rank=dense_ranks.get(idx),
                    rerank_score=round(max(dense_scores.get(idx, 0.0), 0.0), 4),
                )
                for idx, sc in ranked_rrf[:top_k]
            ]

        # Hybrid + Reranker (encode query once instead of per missing candidate)
        q_toks = tokenize(query)
        q_bigrams = {f"{q_toks[i]} {q_toks[i + 1]}" for i in range(len(q_toks) - 1)}
        q_vec_cached = self.embedder.encode_query(query)[0]
        reranked = []
        for idx, rrf_sc in ranked_rrf:
            d_sim = float(dense_scores.get(idx, 0.0))
            if d_sim == 0.0:
                d_sim = float(np.dot(q_vec_cached, self.embeddings[idx]))
            b_norm = float(bm25_scores.get(idx, 0.0)) / max(max_bm25, 1e-6)
            rr_sc = self._rerank_score(query, q_toks, q_bigrams, idx, d_sim, b_norm)
            reranked.append(
                RetrievalHit(
                    chunk=self.chunks[idx],
                    score=round(rrf_sc, 4),
                    bm25_rank=bm25_ranks.get(idx),
                    dense_rank=dense_ranks.get(idx),
                    rerank_score=round(rr_sc, 4),
                )
            )
        reranked.sort(key=lambda h: h.rerank_score, reverse=True)
        return reranked[:top_k]
