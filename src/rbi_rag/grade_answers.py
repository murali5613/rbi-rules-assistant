"""Generate live answers with an LLM (e.g. local Qwen) and grade groundedness & citations."""

from __future__ import annotations

import argparse
import json
import os
import re
import time

from rbi_rag.config import ARTIFACTS_DIR, EVAL_DIR
from rbi_rag.pipeline import RBIRulesAssistant


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"supported": None, "correct": None, "reason": cleaned[:200]}


def run_grading(limit: int = 40, provider: str | None = None) -> dict:
    assistant = RBIRulesAssistant(provider=provider)
    if assistant.generator.provider == "offline":
        raise RuntimeError(
            "Answer grading requires a live LLM. Set LOCAL_LLM_BASE_URL (e.g. Qwen on http://127.0.0.1:8080/v1) "
            "or GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY."
        )

    eval_file = EVAL_DIR / "questions_60.json"
    if not eval_file.exists():
        eval_file = EVAL_DIR / "questions_50.json"
    questions = json.loads(eval_file.read_text())[:limit]

    results = []
    answerable_ok = 0
    answerable_tot = 0
    cited_ok = 0
    oos_ok = 0
    oos_tot = 0

    for q in questions:
        t0 = time.perf_counter()
        resp = assistant.query(q["question"])
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        has_citation = bool(re.search(r"\[[^\]]+,\s*[^\]]+\]", resp.answer))

        if q["answerable"]:
            answerable_tot += 1
            kws = [k.lower() for k in q.get("keywords", [])]
            kw_hits = sum(1 for k in kws if k in resp.answer.lower())
            is_llm_refusal = resp.answer.lstrip().lower().startswith("i cannot answer")
            passed = (not resp.abstained) and has_citation and kw_hits >= 1 and (not is_llm_refusal)
            if passed:
                answerable_ok += 1
            if has_citation and not resp.abstained and not is_llm_refusal:
                cited_ok += 1
        else:
            oos_tot += 1
            refused = resp.abstained or "cannot answer" in resp.answer.lower()
            passed = refused
            if passed:
                oos_ok += 1

        results.append({
            "id": q["id"],
            "category": q.get("category", "answerable" if q["answerable"] else "oos"),
            "question": q["question"],
            "abstained": resp.abstained,
            "has_citation": has_citation,
            "passed": passed,
            "latency_ms": elapsed_ms,
            "answer": resp.answer,
        })
        print(f"  [{q['id']}] {'PASS' if passed else 'FAIL'} | abstained={resp.abstained} | cited={has_citation} | {elapsed_ms}ms", flush=True)

    summary = {
        "model": os.getenv("LOCAL_LLM_MODEL", assistant.generator.model_name),
        "provider": assistant.generator.provider,
        "answerable_passed": answerable_ok,
        "answerable_total": answerable_tot,
        "answerable_accuracy_pct": round(100.0 * answerable_ok / max(answerable_tot, 1), 1),
        "citation_rate_pct": round(100.0 * cited_ok / max(answerable_tot, 1), 1),
        "oos_refused": oos_ok,
        "oos_total": oos_tot,
        "oos_refusal_rate_pct": round(100.0 * oos_ok / max(oos_tot, 1), 1),
        "details": results,
    }
    (ARTIFACTS_DIR / "graded_answers.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate & grade RBI RAG answers with a live/local LLM.")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--provider", default=None)
    args = p.parse_args()
    run_grading(limit=args.limit, provider=args.provider)
