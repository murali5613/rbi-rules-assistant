"""Provider-agnostic LLM adapter + grounded extractive fallback for RBI citations."""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

from rbi_rag.config import MODEL_PRICING_PER_1M
from rbi_rag.retriever import RetrievalHit


@dataclass
class GenerationResult:
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


def estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    ip, op = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    return (in_tok * ip + out_tok * op) / 1_000_000.0


def build_extractive_answer(hits: list[RetrievalHit]) -> str:
    """Deterministic grounded answer citing exact RBI Master Direction paragraphs."""
    top = hits[:2]
    parts = []
    for h in top:
        snippet = h.chunk.text[:360].strip()
        if len(h.chunk.text) > 360:
            cut = snippet.rfind(". ")
            snippet = snippet[: cut + 1] if cut > 120 else snippet + "..."
        parts.append(f"{snippet} [{h.chunk.short_name}, Para {h.chunk.paragraph_num}]")
    return " ".join(parts)


class AnswerGenerator:
    def __init__(self, provider: str | None = None) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER", "auto")).lower()
        if self.provider == "auto":
            if os.getenv("GEMINI_API_KEY"):
                self.provider = "gemini"
            elif os.getenv("OPENAI_API_KEY"):
                self.provider = "openai"
            elif os.getenv("ANTHROPIC_API_KEY"):
                self.provider = "anthropic"
            else:
                self.provider = "offline"

    @property
    def model_name(self) -> str:
        return {
            "gemini": os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            "offline": "offline-extractive",
        }.get(self.provider, "offline-extractive")

    def generate(self, question: str, hits: list[RetrievalHit]) -> GenerationResult:
        extractive = build_extractive_answer(hits)
        if self.provider == "offline":
            return GenerationResult(
                answer=extractive,
                model="offline-extractive",
                input_tokens=sum(len(h.chunk.text) // 4 for h in hits) + len(question) // 4,
                output_tokens=len(extractive) // 4,
                cost_usd=0.0,
            )

        context = "\n\n".join(
            f"[{i+1}] {h.chunk.short_name} (Para {h.chunk.paragraph_num}): {h.chunk.text}"
            for i, h in enumerate(hits)
        )
        system = (
            "You are a compliance assistant for Reserve Bank of India (RBI) Master Directions. "
            "Answer ONLY from the provided excerpts. Cite every factual claim using "
            "[Short Name, Para X]. If the excerpts do not cover the question, reply strictly: "
            "'I cannot answer this based on the indexed RBI Master Directions.'"
        )
        prompt = f"Excerpts:\n{context}\n\nQuestion: {question}"

        if self.provider == "gemini":
            key = os.environ["GEMINI_API_KEY"]
            # Use header instead of ?key= query param so secrets never appear in exception URLs/logs
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
            headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
            with httpx.Client(timeout=60.0) as client:
                r = client.post(url, headers=headers, json={
                    "system_instruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.0},
                })
                r.raise_for_status()
                d = r.json()
            text = d["candidates"][0]["content"]["parts"][0]["text"]
            u = d.get("usageMetadata", {})
            it, ot = int(u.get("promptTokenCount", 400)), int(u.get("candidatesTokenCount", 120))
            return GenerationResult(text, self.model_name, it, ot, estimate_cost(self.model_name, it, ot))

        if self.provider == "openai":
            key = os.environ["OPENAI_API_KEY"]
            with httpx.Client(timeout=30.0) as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": self.model_name,
                        "temperature": 0.0,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    },
                )
                r.raise_for_status()
                d = r.json()
            text = d["choices"][0]["message"]["content"]
            u = d.get("usage", {})
            it, ot = int(u.get("prompt_tokens", 400)), int(u.get("completion_tokens", 120))
            return GenerationResult(text, self.model_name, it, ot, estimate_cost(self.model_name, it, ot))

        if self.provider == "anthropic":
            key = os.environ["ANTHROPIC_API_KEY"]
            with httpx.Client(timeout=30.0) as client:
                r = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                    json={
                        "model": self.model_name,
                        "max_tokens": 512,
                        "temperature": 0.0,
                        "system": system,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                r.raise_for_status()
                d = r.json()
            text = d["content"][0]["text"]
            u = d.get("usage", {})
            it, ot = int(u.get("input_tokens", 400)), int(u.get("output_tokens", 120))
            return GenerationResult(text, self.model_name, it, ot, estimate_cost(self.model_name, it, ot))

        return GenerationResult(extractive, "offline-extractive", 0, 0, 0.0)
