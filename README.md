# RBI Rules Assistant (Hybrid RAG)

A citation-grounded compliance Q&A API built over **4 official Reserve Bank of India (RBI) Master Directions** (`1,304` paragraph-numbered chunks):

1. **KYC Master Direction (2016)** — 671 chunks
2. **Prepaid Payment Instruments (PPI) Master Direction (2021)** — 293 chunks
3. **Outsourcing of IT Services Master Direction (2023)** — 181 chunks
4. **IT Governance, Risk, Controls and Assurance Practices Directions (2023)** — 159 chunks

Every answer cites the exact `[Short Name, Para X]` source paragraph and **declines out-of-scope questions** when the rerank relevance score falls below the calibrated threshold (`0.40`).

![Retrieval Ablation](reports/figures/retrieval_ablation.png)

## 50-Question Evaluation (40 Answerable + 10 Out-of-Scope)

| Retrieval Mode | Hit@1 | Hit@5 | MRR | Answer Accuracy | Out-of-Scope Decline | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FAISS Dense-Only (`IndexFlatIP`) | 67.5% | 85.0% | 0.737 | 77.5% | — | 9.0 ms |
| BM25 Keyword-Only | 82.5% | 95.0% | 0.877 | 90.0% | — | 1.6 ms |
| Hybrid (BM25 + FAISS RRF) | 77.5% | 95.0% | 0.849 | 90.0% | — | 12.0 ms |
| **Hybrid + Reranker (best)** | **82.5%** | **95.0%** | **0.880** | **92.5%** | **100.0% (10/10)** | **64.7 ms** |

## Chunk Size & Cost/Latency Comparison

![Chunk Size Trade-Off](reports/figures/chunk_size_tradeoff.png)

| Chunk Size (80-char overlap) | Total Chunks | Hit@5 | Hit@1 | MRR | Abstain (OOS) | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 350 chars | 1,609 | 92.5% | 82.5% | 0.875 | 100.0% | 57.4 ms |
| **550 chars (chosen)** | **1,304** | **95.0%** | **82.5%** | **0.880** | **100.0%** | **63.8 ms** |
| 900 chars | 1,211 | 92.5% | 87.5% | 0.900 | 100.0% | 62.2 ms |

| LLM Option (avg 452 in / 140 out tokens) | Cost / Question | Cost / 1,000 Questions |
| --- | ---: | ---: |
| **Gemini 2.0 Flash (chosen)** | **$0.000101** | **$0.101** |
| GPT-4o-mini | $0.000152 | $0.152 |
| Claude 3.5 Haiku | $0.000922 | $0.922 |
| Offline Extractive Fallback (CI/demo) | $0.000000 | $0.000 |

**Design decision:** Chose **550-char chunks + Hybrid (BM25 + FAISS RRF) + Reranker + Gemini 2.0 Flash** because it achieves the highest **Hit@5 (95.0%)**, **100% out-of-scope decline (10/10; only 2/40 borderline false abstains)**, tight paragraph-level citations, and the lowest hosted API cost (**~$0.10 per 1,000 questions**).

> **Note on embeddings:** Default CI/offline mode uses 256-dim L2-normalized TF-IDF SVD dense vectors (`tfidf_svd_256`) in `faiss.IndexFlatIP` for zero-network reproducibility. Set `EMBEDDING_BACKEND=st` to switch to `BAAI/bge-small-en-v1.5` neural embeddings.

## Quickstart

```bash
pip install -r requirements.txt
# Set GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY (or use offline extractive fallback)
PYTHONPATH=src python -m rbi_rag.ingest
PYTHONPATH=src python -m rbi_rag.benchmark
PYTHONPATH=src uvicorn rbi_rag.api:app --reload
```

### Docker & Tests

```bash
docker build -t rbi-rules-assistant .
docker run -p 8000:8000 rbi-rules-assistant
PYTHONPATH=src pytest -v
```
