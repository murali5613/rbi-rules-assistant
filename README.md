# RBI Rules Assistant (Hybrid RAG)

A citation-grounded compliance Q&A API built over **4 official Reserve Bank of India (RBI) Master Directions** (`1,304` chunks):

1. **KYC Master Direction (2016)** *(archived — **repealed November 28, 2025** and superseded by entity-specific 2025 KYC Directions such as Commercial Banks – KYC Directions, 2025; circular `RBI/2025-26/101`)* — 671 chunks
2. **Prepaid Payment Instruments (PPI) Master Direction (2021)** — 293 chunks
3. **Outsourcing of IT Services Master Direction (2023)** — 181 chunks
4. **IT Governance, Risk, Controls and Assurance Practices Directions (2023)** — 159 chunks

> **Important engineering disclosures:**
> - **Regulatory currency:** The 2016 KYC text (~51% of chunks) is retained strictly as an **archived historical corpus** and tagged accordingly in citation labels.
> - **Offline retrieval components:** Default CI/offline mode uses **256-dim TF-IDF + TruncatedSVD (LSA) vectors** in `faiss.IndexFlatIP` (not neural embeddings) and a **weighted heuristic lexical/stem/bigram/dense reranker** (not a neural cross-encoder). Set `EMBEDDING_BACKEND=st` to switch to `BAAI/bge-small-en-v1.5` neural embeddings.
> - **Citation numbering:** `72 / 1,304` chunks carry extracted official RBI clause numbers (e.g., `5.11`, `16.2`); the remaining `1,232` unnumbered HTML paragraphs are explicitly labelled `block-N` rather than presented as official RBI paragraph numbers.
> - **Evaluation scope:** The offline benchmark evaluates **retrieval only** (strict exact-passage match and looser keyword-match diagnostics). **No LLM answer grading has been run.**

![Retrieval Comparison](reports/figures/retrieval_ablation.png)

## 50-Question Retrieval Benchmark (40 Answerable + 10 Out-of-Scope)

| Retrieval Mode | Strict Exact-Passage Hit@5 | Keyword-Match Hit@5 | MRR (kw) | Top-2 KW Coverage *(not LLM-graded)* | OOS Decline | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 Keyword-Only | **33/40 (82.5%)** | 95.0% | 0.877 | 90.0% | — | **1.3 ms** |
| TF-IDF/SVD Dense (`FAISS`) | 28/40 (70.0%) | 85.0% | 0.737 | 77.5% | — | 9.1 ms |
| Hybrid (BM25 + FAISS RRF) | 32/40 (80.0%) | 95.0% | 0.849 | 90.0% | — | 12.2 ms |
| Hybrid + Heuristic Rerank | 32/40 (80.0%) | 95.0% | **0.880** | **92.5%** | **10/10 (100%)** | 65.9 ms |

**Honest takeaway:** On exact-wording regulatory text with TF-IDF/SVD vectors, **plain BM25 already matches or beats the offline hybrid setup** on strict exact-passage Hit@5 (**33/40 = 82.5%** vs **32/40 = 80.0%**) at ~50× lower latency (`1.3 ms` vs `65.9 ms`). The heuristic reranker slightly improves keyword MRR (`0.877 → 0.880`) and provides the calibrated `0.40` abstention gate that refuses **10/10** out-of-scope questions (with **2/40** borderline false abstains).

## Chunk Size & Hosted LLM Cost Estimates

![Chunk Size Trade-Off](reports/figures/chunk_size_tradeoff.png)

| Chunk Size (80-char overlap) | Total Chunks | Strict Hit@5 | KW Hit@5 | MRR (kw) | OOS Decline | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 350 chars | 1,609 | 32/40 (80.0%) | 92.5% | 0.875 | 100.0% | 68.2 ms |
| **550 chars (chosen)** | **1,304** | **32/40 (80.0%)** | **95.0%** | **0.880** | **100.0%** | **55.8 ms** |
| 900 chars | 1,211 | 31/40 (77.5%) | 92.5% | 0.900 | 100.0% | 61.3 ms |

| LLM Option (avg 454 in / 140 out tokens) | Est. Cost / Question | Est. Cost / 1,000 Questions |
| --- | ---: | ---: |
| **Gemini 3.6 Flash (default; `gemini-2.0-flash` retired Jun 2026)** | **$0.000152** | **$0.152** |
| GPT-4o-mini | $0.000152 | $0.152 |
| Claude 3.5 Haiku | $0.000923 | $0.923 |
| Offline Extractive Fallback (CI/demo) | $0.000000 | $0.000 |

## Quickstart

```bash
pip install -r requirements.txt
# Optional: set GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
# Optional: set EMBEDDING_BACKEND=st to use BAAI/bge-small-en-v1.5 neural embeddings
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
