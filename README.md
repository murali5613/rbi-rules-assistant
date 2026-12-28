# RBI Rules Assistant (Hybrid RAG)

A citation-grounded compliance Q&A API built over **4 official Reserve Bank of India (RBI) Master Directions** (`1,306` **sentence-boundary-split** chunks):

1. **KYC Master Direction (2016)** *(archived — **repealed November 28, 2025** and superseded by entity-specific 2025 KYC Directions such as Commercial Banks – KYC Directions, 2025; circular `RBI/2025-26/101`)*
2. **Prepaid Payment Instruments (PPI) Master Direction (2021)**
3. **Outsourcing of IT Services Master Direction (2023)**
4. **IT Governance, Risk, Controls and Assurance Practices Directions (2023)**

> **Important engineering disclosures:**
> - **Regulatory currency:** The 2016 KYC text (~51% of chunks) is retained strictly as an **archived historical corpus** and tagged accordingly in citation labels. (Automated replacement via `rbidocs.rbi.org.in` PDF downloads was blocked by server TLS drops; swap the HTML/PDF into `data/raw/` and re-run `ingest` when downloaded locally.)
> - **Offline retrieval components:** Default CI/offline mode uses **256-dim TF-IDF + TruncatedSVD (LSA) vectors** in `faiss.IndexFlatIP` (not neural embeddings) and a **weighted heuristic lexical/stem/bigram/dense reranker** (not a neural cross-encoder). Set `EMBEDDING_BACKEND=st` to switch to `BAAI/bge-small-en-v1.5`.
> - **Citation numbering:** `72 / 1,306` chunks carry extracted official RBI clause numbers (e.g., `5.11`, `16.2`); the remaining `1,234` unnumbered HTML paragraphs are explicitly labelled `block-N`.
> - **Answer generation:** Set `LOCAL_LLM_BASE_URL` (e.g. local Qwen 4 35B) or a hosted API key so the LLM synthesizes concise cited answers instead of using the offline extractive fallback.

![Retrieval Comparison](reports/figures/retrieval_ablation.png)

## Live LLM-Generated Answer Grading (Local Qwen 4 35B, 60 Questions)

Evaluated end-to-end with local **`qwen4-35b-a3b-gsq-rco-iq3_xxs`** (`http://127.0.0.1:8080/v1`, **\$0.00 cost**) generating concise cited answers (`artifacts/graded_answers.json`):

| Metric | Result |
| --- | ---: |
| **Manual Audit (all 40 answerable Qs; `eval/manual_grades.json`)** | **31 right (77.5%) · 4 partial (10.0%) · 5 wrong/refused (12.5%)** |
| **Automated Non-Refusal Check** *(cited + keyword + not "I cannot answer")* | **35 / 40 (87.5%)** |
| **Inline Citation Rate** *(non-refused answers)* | **36 / 40 (90.0%)** |
| **Out-of-Scope Refusal** *(10 general + 10 near-domain banking)* | **20 / 20 (100.0%)** |

- **Manual audit notes:**
  - **Partial (4):** `Q05` (no formal definition retrieved, gave correct practical description), `Q09` (missed the 10% ownership threshold for companies), `Q23` (answered closed PPIs, omitted gift PPIs), `Q24` (missed exact ₹10,000/month cap clause).
  - **Wrong / refused (5):** `Q03` (LLM refused — only retrieved PEP definition, missed permission clause), `Q11` & `Q25` (retrieval gate abstained), `Q15` (LLM refused), `Q26` (said "all" instead of *Material* IT outsourcing arrangements).

*(Defense-in-depth highlight: 19/20 out-of-scope questions were blocked by the `0.40` retrieval gate, and the 1 near-domain banking question that passed the gate — Q60, priority sector lending — was cleanly refused by Qwen reading the retrieved excerpts.)*

## 60-Question Retrieval Benchmark (40 Answerable + 10 General OOS + 10 Near-Domain Banking OOS)

| Retrieval Mode | Strict Exact-Passage Hit@5 | Keyword-Match Hit@5 | MRR (kw) | Top-2 KW Coverage *(not LLM-graded)* | OOS Decline | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 Keyword-Only | **33/40 (82.5%)** | 95.0% | 0.877 | 90.0% | — | **2.1 ms** |
| TF-IDF/SVD Dense (`FAISS`) | 27/40 (67.5%) | 82.5% | 0.734 | 77.5% | — | 75.7 ms |
| Hybrid (BM25 + FAISS RRF) | 31/40 (77.5%) | 95.0% | 0.833 | 90.0% | — | 77.4 ms |
| Hybrid + Heuristic Rerank | 32/40 (80.0%) | 95.0% | **0.881** | **92.5%** | **19/20 (95.0%)** | 144.0 ms |

- **Abstention breakdown at threshold `0.40`:**
  - General out-of-scope (e.g., biryani recipe, UEFA, IRS 1040): **`10 / 10` (100%) declined**
  - **Near-domain banking out-of-scope** (e.g., repo rate, UPI MDR, DICGC limit, Basel III CET1, Section 80C, Section 138 cheque bounce): **`9 / 10` (90%) declined**
  - Borderline false abstains on answerable RBI questions: **`2 / 40`**

**Honest takeaway:** On exact-wording regulatory text with TF-IDF/SVD vectors, **plain BM25 already matches or beats the offline hybrid setup** on strict exact-passage Hit@5 (**33/40** vs **32/40**) at much lower latency. The heuristic reranker slightly lifts keyword MRR (`0.877 → 0.881`) and powers the `0.40` abstention gate.

## Chunk Size (Sentence-Boundary Split) & LLM Cost Estimates

![Chunk Size Trade-Off](reports/figures/chunk_size_tradeoff.png)

| Chunk Size (80-char overlap) | Total Chunks | Strict Hit@5 | KW Hit@5 | MRR (kw) | OOS Decline (of 20) | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 350 chars | 1,592 | 31/40 (77.5%) | 92.5% | 0.863 | 90.0% | 149.1 ms |
| **550 chars (chosen)** | **1,306** | **32/40 (80.0%)** | **95.0%** | **0.881** | **95.0%** | **155.6 ms** |
| 900 chars | 1,211 | 31/40 (77.5%) | 92.5% | 0.900 | 95.0% | 171.3 ms |

| LLM Option (avg 452 in / 140 out tokens) | Input / Output (per 1M) | Est. Cost / Question | Est. Cost / 1,000 Questions |
| --- | ---: | ---: | ---: |
| **Local Qwen (LM Studio / Ollama / llama.cpp)** | **$0.00 / $0.00** | **$0.000000** | **$0.000** |
| Claude Haiku 5.5 (`claude-haiku-5-5`, ≤100K ctx) | $0.10 / $0.50 | $0.000115 | $0.115 |
| GPT-4o-mini | $0.15 / $0.60 | $0.000152 | $0.152 |
| Gemini 3.6 Flash (`gemini-3.6-flash`) | $1.50 / $7.50 | $0.001728 | $1.728 |

## Quickstart & Live Answer Grading

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m rbi_rag.ingest
PYTHONPATH=src python -m rbi_rag.benchmark

# Generate & grade real cited answers using local Qwen 4 35B
LOCAL_LLM_BASE_URL="http://127.0.0.1:8080/v1" \
LOCAL_LLM_MODEL="qwen4-35b-a3b-gsq-rco-iq3_xxs" \
PYTHONPATH=src python -m rbi_rag.grade_answers

# Serve API & run tests
PYTHONPATH=src uvicorn rbi_rag.api:app --reload
PYTHONPATH=src pytest -v
```
