"""
Turn page artifacts into retrievable text chunks (generic; any PDF).

Rules (v1):
  - Always chunk non-trivial native_text.
  - Also chunk OCR text whenever a page artifact has OCR (chart-render path),
    tagged type=ocr + figure_id. Some overlap with native is OK for v1;
    eval/rerank will show if it hurts precision on this corpus.
  - Drop ultra-short fragments after splitting.
  - No embeddings here — text + metadata only.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

SCHEMA_VERSION = "chunk.v1"
DEFAULT_CHUNK_CHARS = 800
DEFAULT_CHUNK_OVERLAP = 120
MIN_NATIVE_CHARS = 40
MIN_CHUNK_CHARS = 20
# Legacy name kept for manifests/scripts; OCR is included whenever present.
OCR_NATIVE_CHAR_MAX = 500


@dataclass
class Chunk:
    chunk_id: str
    text: str
    pdf_name: str
    pdf_stem: str
    page: int
    page_id: str
    type: str  # "native" | "ocr"
    figure_id: str | None
    chunk_index: int
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def metadata(self) -> dict[str, Any]:
        return {
            "pdf_name": self.pdf_name,
            "pdf_stem": self.pdf_stem,
            "page": self.page,
            "page_id": self.page_id,
            "type": self.type,
            "figure_id": self.figure_id,
            "chunk_index": self.chunk_index,
            "schema_version": self.schema_version,
        }


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(
    text: str,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Paragraph-aware character chunking with overlap."""
    text = _normalize_whitespace(text)
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]

    # Prefer splitting on blank lines, then single newlines, then spaces.
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks: list[str] = []
    buf = ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    for para in paragraphs:
        candidate = f"{buf}\n\n{para}".strip() if buf else para
        if len(candidate) <= chunk_chars:
            buf = candidate
            continue
        # Buffer full — flush, then split long paragraph if needed.
        flush()
        if len(para) <= chunk_chars:
            buf = para
            continue
        start = 0
        while start < len(para):
            end = min(start + chunk_chars, len(para))
            # Try not to cut mid-word when possible.
            if end < len(para):
                cut = para.rfind(" ", start, end)
                if cut > start + chunk_chars // 2:
                    end = cut
            piece = para[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(para):
                break
            start = max(end - overlap, start + 1)

    flush()

    # Apply overlap between consecutive chunks when we flushed on paragraph boundaries
    # without window overlap — only if a chunk is shorter and we want continuity:
    # For v1 paragraph packing, overlap is mainly for long-paragraph splits above.
    return chunks


def chunks_from_page_artifact(
    page_data: dict[str, Any],
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    page_id = page_data["page_id"]
    pdf_name = page_data["pdf_name"]
    pdf_stem = page_data.get("pdf_stem") or Path(pdf_name).stem
    page = int(page_data["page"])
    native_chars = int(page_data.get("native_chars") or 0)
    out: list[Chunk] = []

    native = page_data.get("native_text") or ""
    if native_chars >= MIN_NATIVE_CHARS or len(_normalize_whitespace(native)) >= MIN_NATIVE_CHARS:
        native_parts = [
            p
            for p in split_text(native, chunk_chars=chunk_chars, overlap=overlap)
            if len(p) >= MIN_CHUNK_CHARS
        ]
        for i, piece in enumerate(native_parts):
            out.append(
                Chunk(
                    chunk_id=f"{page_id}__native__{i:03d}",
                    text=piece,
                    pdf_name=pdf_name,
                    pdf_stem=pdf_stem,
                    page=page,
                    page_id=page_id,
                    type="native",
                    figure_id=None,
                    chunk_index=i,
                )
            )

    ocr = page_data.get("ocr")
    include_ocr = isinstance(ocr, dict) and bool((ocr.get("full_text") or "").strip())
    if include_ocr:
        figure_id = None
        for im in page_data.get("images") or []:
            if im.get("source") == "page_render":
                figure_id = im.get("figure_id")
                break
        ocr_parts = [
            p
            for p in split_text(ocr["full_text"], chunk_chars=chunk_chars, overlap=overlap)
            if len(p) >= MIN_CHUNK_CHARS
        ]
        for i, piece in enumerate(ocr_parts):
            out.append(
                Chunk(
                    chunk_id=f"{page_id}__ocr__{i:03d}",
                    text=piece,
                    pdf_name=pdf_name,
                    pdf_stem=pdf_stem,
                    page=page,
                    page_id=page_id,
                    type="ocr",
                    figure_id=figure_id,
                    chunk_index=i,
                )
            )

    return out


def iter_page_json_files(pages_dir: Path) -> Iterator[Path]:
    yield from sorted(pages_dir.glob("*/page.json"))


def build_chunks_from_pages_dir(
    pages_dir: Path,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in iter_page_json_files(pages_dir):
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks.extend(
            chunks_from_page_artifact(data, chunk_chars=chunk_chars, overlap=overlap)
        )
    return chunks
