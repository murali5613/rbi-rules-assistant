"""Benchmark retrieval modes (BM25, dense, hybrid, hybrid+rerank), chunk sizes, and LLM cost/latency."""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rbi_rag.config import (
    ARTIFACTS_DIR,
    DEFAULT_ABSTAIN_THRESHOLD,
    EVAL_DIR,
    FIGURES_DIR,
    MODEL_PRICING_PER_1M,
)
from rbi_rag.ingest import build_corpus, save_corpus
from rbi_rag.pipeline import RBIRulesAssistant
from rbi_rag.retriever import HybridRetriever, SearchMode

PALETTE = {"navy": "#1B2A4A", "teal": "#0D9488", "amber": "#D97706", "coral": "#DC2626", "slate": "#64748B"}


def _is_relevant_hit(chunk, item: dict) -> bool:
    if chunk.doc_id != item["doc_id"]:
        return False
    low = chunk.text.lower()
    # Consider hit relevant if it matches the target doc AND at least 1 key compliance phrase/term
    # (or 2+ when multiple keywords are given, so evaluation is strict!)
    kws = [k.lower() for k in item["keywords"]]
    matched = sum(1 for k in kws if k in low)
    if len(kws) >= 3:
        return matched >= 2
    return matched >= 1


def eval_mode(retriever: HybridRetriever, questions: list[dict], mode: SearchMode, top_k: int = 5) -> dict:
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    hit1 = 0
    hit5 = 0
    rr_sum = 0.0
    ans_ok = 0
    latencies = []

    for q in answerable:
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], top_k=top_k, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)

        rel_ranks = [r + 1 for r, h in enumerate(hits) if _is_relevant_hit(h.chunk, q)]
        if rel_ranks:
            hit5 += 1
            rr_sum += 1.0 / rel_ranks[0]
            if rel_ranks[0] == 1:
                hit1 += 1
        # Simulated extractive answer check using top-2 retrieved chunks
        top2_text = " ".join(h.chunk.text.lower() for h in hits[:2])
        kws = [k.lower() for k in q["keywords"]]
        if hits[:2] and hits[0].chunk.doc_id == q["doc_id"] and sum(1 for k in kws if k in top2_text) >= 1:
            ans_ok += 1

    # Abstention check for hybrid_rerank threshold
    abstain_ok = 0
    if mode == "hybrid_rerank":
        for q in unanswerable:
            hits = retriever.search(q["question"], top_k=top_k, mode=mode)
            if not hits or hits[0].rerank_score < DEFAULT_ABSTAIN_THRESHOLD:
                abstain_ok += 1

    n = len(answerable)
    return {
        "mode": mode,
        "hit_at_1_pct": round(100.0 * hit1 / n, 1),
        "hit_at_5_pct": round(100.0 * hit5 / n, 1),
        "mrr": round(rr_sum / n, 3),
        "answer_accuracy_pct": round(100.0 * ans_ok / n, 1),
        "abstention_accuracy_pct": round(100.0 * abstain_ok / len(unanswerable), 1) if mode == "hybrid_rerank" else None,
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
    }


def make_charts(mode_results: list[dict], chunk_results: list[dict]) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "axes.titleweight": "bold",
    })

    # 1. Retrieval Ablation Bar Chart
    labels = ["BM25\n(Keyword)", "FAISS Dense\n(Embedding)", "Hybrid\n(RRF)", "Hybrid +\nReranker"]
    hit5 = [r["hit_at_5_pct"] for r in mode_results]
    hit1 = [r["hit_at_1_pct"] for r in mode_results]
    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - w / 2, hit5, width=w, color=PALETTE["teal"], label="Hit@5 (%)")
    b2 = ax.bar(x + w / 2, hit1, width=w, color=PALETTE["navy"], label="Hit@1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Retrieval Accuracy (%)")
    ax.set_title("RBI Master Directions RAG — Retrieval Ablation (40 Answerable / 50 Total Qs)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "retrieval_ablation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Chunk Size Trade-off Chart
    sizes = [str(r["chunk_size"]) for r in chunk_results]
    h5_c = [r["hit_at_5_pct"] for r in chunk_results]
    lat_c = [r["avg_latency_ms"] for r in chunk_results]

    fig, ax1 = plt.subplots(figsize=(8.2, 4.5))
    ax1.bar(sizes, h5_c, width=0.5, color=PALETTE["navy"], alpha=0.88, label="Hit@5 (%)")
    ax1.set_ylim(0, 110)
    ax1.set_xlabel("Chunk Size (Characters, 80-char Overlap)")
    ax1.set_ylabel("Hit@5 (%)", color=PALETTE["navy"])
    ax1.set_title("Chunk Size Comparison: Accuracy vs Query Latency")
    for i, v in enumerate(h5_c):
        ax1.text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold", color=PALETTE["navy"])

    ax2 = ax1.twinx()
    ax2.plot(sizes, lat_c, color=PALETTE["amber"], marker="o", lw=2.4, ms=7, label="Avg Latency (ms)")
    ax2.set_ylabel("Avg Retrieval Latency (ms)", color=PALETTE["amber"])
    ax2.grid(False)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, facecolor="white")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "chunk_size_tradeoff.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    questions = json.loads((EVAL_DIR / "questions_50.json").read_text())

    # 1. Compare chunk sizes using hybrid_rerank
    print("Benchmarking chunk sizes (350, 550, 900 chars)...")
    chunk_results = []
    chosen_chunks = None
    chosen_retriever = None
    for size in (350, 550, 900):
        chunks = build_corpus(chunk_size=size, chunk_overlap=80)
        retriever = HybridRetriever(chunks)
        res = eval_mode(retriever, questions, mode="hybrid_rerank")
        chunk_results.append({
            "chunk_size": size,
            "num_chunks": len(chunks),
            "hit_at_5_pct": res["hit_at_5_pct"],
            "hit_at_1_pct": res["hit_at_1_pct"],
            "mrr": res["mrr"],
            "answer_accuracy_pct": res["answer_accuracy_pct"],
            "abstention_accuracy_pct": res["abstention_accuracy_pct"],
            "avg_latency_ms": res["avg_latency_ms"],
        })
        if size == 550:
            chosen_chunks = chunks
            chosen_retriever = retriever
        print(f"  chunk_size={size} ({len(chunks)} chunks): Hit@5={res['hit_at_5_pct']}%, MRR={res['mrr']}, Abstain={res['abstention_accuracy_pct']}%")

    assert chosen_chunks is not None and chosen_retriever is not None
    save_corpus(chosen_chunks)

    # 2. Retrieval mode ablation on chosen 550-char chunks
    print("\nBenchmarking retrieval modes on 550-char corpus...")
    mode_results = []
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        res = eval_mode(chosen_retriever, questions, mode=mode)  # type: ignore[arg-type]
        mode_results.append(res)
        print(f"  {mode:15s}: Hit@1={res['hit_at_1_pct']}% | Hit@5={res['hit_at_5_pct']}% | MRR={res['mrr']} | Ans={res['answer_accuracy_pct']}% | {res['avg_latency_ms']}ms")

    # 3. Also log retrieval mode speed + chunk-size summary cleanly
    # (threshold already evaluated across answerable + OOS in eval_mode)
    assistant = RBIRulesAssistant(chunks=chosen_chunks)
    false_abstains = 0
    true_abstains = 0
    avg_prompt_tokens = []
    for q in questions:
        resp = assistant.query(q["question"])
        if q["answerable"]:
            if resp.abstained:
                false_abstains += 1
            else:
                avg_prompt_tokens.append(sum(len(c["excerpt"]) // 4 for c in resp.citations) + 180)
        else:
            if resp.abstained:
                true_abstains += 1

    # 4. Estimated cost per query across LLM options (based on real avg context tokens)
    in_tok = int(np.mean(avg_prompt_tokens)) if avg_prompt_tokens else 520
    out_tok = 140
    model_costs = []
    for model_name, (in_p, out_p) in MODEL_PRICING_PER_1M.items():
        cost_q = (in_tok * in_p + out_tok * out_p) / 1_000_000.0
        model_costs.append({
            "model": model_name,
            "avg_input_tokens": in_tok,
            "avg_output_tokens": out_tok,
            "cost_per_question_usd": round(cost_q, 6),
            "cost_per_1000_questions_usd": round(cost_q * 1000, 3),
        })

    make_charts(mode_results, chunk_results)

    payload = {
        "corpus": {
            "num_documents": 4,
            "documents": [
                "KYC Master Direction (2016)",
                "PPI Master Direction (2021)",
                "IT Outsourcing MD (2023)",
                "IT Governance MD (2023)",
            ],
            "chosen_chunk_size": 550,
            "chosen_chunk_overlap": 80,
            "num_chunks": len(chosen_chunks),
            "embedding_backend": chosen_retriever.embedder.backend_name,
        },
        "eval_set": {
            "total_questions": len(questions),
            "answerable_questions": sum(1 for q in questions if q["answerable"]),
            "out_of_scope_questions": sum(1 for q in questions if not q["answerable"]),
            "abstain_threshold": DEFAULT_ABSTAIN_THRESHOLD,
        },
        "retrieval_ablation": mode_results,
        "chunk_size_comparison": chunk_results,
        "end_to_end_abstention": {
            "true_abstains_of_10": true_abstains,
            "out_of_scope_decline_rate_pct": round(100.0 * true_abstains / 10, 1),
            "false_abstains_of_40": false_abstains,
        },
        "model_cost_estimates": model_costs,
    }
    (ARTIFACTS_DIR / "benchmark_results.json").write_text(json.dumps(payload, indent=2))
    print("\nSaved benchmark_results.json and charts!")


if __name__ == "__main__":
    main()
