"""Parse official RBI Master Directions HTML/PDF files into paragraph-cited chunks."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rbi_rag.config import (
    ARTIFACTS_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    LOCAL_RAW_DIR,
    RBI_DOCUMENTS,
    SHARED_RAW_DIR,
)

SKIP_SUBSTRINGS = (
    "utkarsh",
    "reserve bank of india has started issuing master directions",
    "site is best viewed",
    "copyright reserve bank of india",
    "master directions | official website",
)

SECTION_NUM_RE = re.compile(r"^(?:(?:[ivxlcdm]+)\.\s*\d*\s*)?(\d+(?:\.\d+){0,3})[\.\)]\s+", re.IGNORECASE)


@dataclass
class RegulatoryChunk:
    chunk_id: str
    doc_id: str
    short_name: str
    doc_title: str
    paragraph_num: str
    is_official_num: bool
    chunk_index: int
    char_len: int
    text: str
    source_url: str


def resolve_raw_dir() -> Path:
    if (LOCAL_RAW_DIR / RBI_DOCUMENTS[0]["file"]).exists():
        return LOCAL_RAW_DIR
    if (SHARED_RAW_DIR / RBI_DOCUMENTS[0]["file"]).exists():
        return SHARED_RAW_DIR
    raise FileNotFoundError(f"RBI HTML documents not found in {LOCAL_RAW_DIR} or {SHARED_RAW_DIR}.")


def _clean_text(raw: str) -> str:
    txt = re.sub(r"\s+", " ", raw).strip()
    return txt.replace("\xa0", " ").replace("“", '"').replace("”", '"').replace("’", "'")


def _extract_paragraphs_from_html(path: Path) -> list[str]:
    soup = BeautifulSoup(path.read_text(errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()

    raw_paras: list[str] = []
    for el in soup.find_all(["p", "li", "td"]):
        txt = _clean_text(el.get_text(" "))
        if len(txt) < 100 or len(txt) > 5000:
            continue
        low = txt.lower()
        if any(skip in low for skip in SKIP_SUBSTRINGS):
            continue
        raw_paras.append(txt)

    # Deduplicate while preserving original order; skip huge navigation blocks
    seen: set[str] = set()
    uniq: list[str] = []
    for t in raw_paras:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def _extract_paragraphs_from_pdf(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    paras: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        for block in re.split(r"\n{2,}", text):
            cleaned = _clean_text(block)
            if len(cleaned) >= 100:
                paras.append(cleaned)
    return paras


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    step = max(100, max_chars - overlap)
    start = 0
    while start < len(text):
        end = start + max_chars
        if end < len(text):
            # Prefer snapping to sentence or whitespace boundary
            snap = text.rfind(". ", start + step // 2, end)
            if snap != -1:
                end = snap + 1
            else:
                ws = text.rfind(" ", start + step // 2, end)
                if ws != -1:
                    end = ws
        piece = text[start:end].strip()
        if len(piece) >= 60:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def build_corpus(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    raw_dir: Path | None = None,
) -> list[RegulatoryChunk]:
    src = raw_dir or resolve_raw_dir()
    chunks: list[RegulatoryChunk] = []
    idx = 0

    for meta in RBI_DOCUMENTS:
        file_path = src / meta["file"]
        if not file_path.exists():
            continue
        paras = (
            _extract_paragraphs_from_pdf(file_path)
            if file_path.suffix.lower() == ".pdf"
            else _extract_paragraphs_from_html(file_path)
        )
        for p_i, para in enumerate(paras, start=1):
            match = SECTION_NUM_RE.match(para)
            is_official = bool(match)
            # Label unnumbered HTML blocks honestly as block-N instead of implying an RBI para #
            para_label = match.group(1) if match else f"block-{p_i}"
            for piece in _split_long_text(para, chunk_size, chunk_overlap):
                idx += 1
                chunks.append(
                    RegulatoryChunk(
                        chunk_id=f"{meta['doc_id']}::{para_label}::{idx}",
                        doc_id=meta["doc_id"],
                        short_name=meta["short_name"],
                        doc_title=meta["title"],
                        paragraph_num=para_label,
                        is_official_num=is_official,
                        chunk_index=idx,
                        char_len=len(piece),
                        text=piece,
                        source_url=meta["source_url"],
                    )
                )
    return chunks


def save_corpus(
    chunks: list[RegulatoryChunk],
    out_path: Path | None = None,
) -> Path:
    dest = out_path or (ARTIFACTS_DIR / "chunks.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False))
    return dest


def load_corpus(path: Path | None = None) -> list[RegulatoryChunk]:
    src = path or (ARTIFACTS_DIR / "chunks.json")
    data = json.loads(src.read_text())
    return [RegulatoryChunk(**row) for row in data]


if __name__ == "__main__":
    corpus = build_corpus()
    saved = save_corpus(corpus)
    by_doc: dict[str, int] = {}
    for c in corpus:
        by_doc[c.doc_id] = by_doc.get(c.doc_id, 0) + 1
    print(f"Saved {len(corpus):,} chunks to {saved}")
    for doc_id, count in by_doc.items():
        print(f"  {doc_id:24s}: {count:>5,d} chunks")
