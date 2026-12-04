"""
Build a canonical per-page ingest artifact (generic; any shareholder-style PDF).

For one (pdf_path, page_number):
  - native text via PyMuPDF
  - embedded raster images saved to disk
  - optional page render + PaddleOCR when the page looks chart-heavy
    (many vector drawings / few rasters) OR when forced

This module does not chunk, embed, caption, or index.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# Avoid oneDNN/PIR crashes seen with newer Paddle builds on some Windows CPUs.
os.environ.setdefault("FLAGS_use_mkldnn", "0")

import fitz

# Heuristic thresholds for "should we OCR a page render?"
# Tuned for slide/letter pages with vector charts; safe defaults for other PDFs.
MIN_DRAWINGS_FOR_RENDER = 8
MAX_EMBEDDED_IMAGES_FOR_AUTO_RENDER = 1
RENDER_ZOOM = 2.0


@dataclass
class ImageArtifact:
    figure_id: str
    source: str  # "embedded" | "page_render"
    path: str
    width: int | None = None
    height: int | None = None
    ext: str | None = None
    bytes: int | None = None
    xref: int | None = None


@dataclass
class OcrArtifact:
    engine: str
    lang: str
    source_image: str
    n_lines: int
    full_text: str
    lines: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PageArtifact:
    schema_version: str
    pdf_name: str
    pdf_stem: str
    page: int  # 1-based
    page_id: str
    native_text: str
    native_chars: int
    n_embedded_images: int
    n_drawings: int
    render_triggered: bool
    render_reason: str | None
    images: list[ImageArtifact] = field(default_factory=list)
    ocr: OcrArtifact | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _slug(name: str) -> str:
    stem = Path(name).stem
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    return slug[:80] or "doc"


def _page_id(pdf_name: str, page: int) -> str:
    return f"{_slug(pdf_name)}__p{page:04d}"


def _short_hash(path: Path) -> str:
    h = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    return h


def should_render_for_ocr(
    n_drawings: int,
    n_embedded_images: int,
    force: bool = False,
) -> tuple[bool, str]:
    if force:
        return True, "force"
    if n_drawings >= MIN_DRAWINGS_FOR_RENDER and n_embedded_images <= MAX_EMBEDDED_IMAGES_FOR_AUTO_RENDER:
        return True, f"drawings>={MIN_DRAWINGS_FOR_RENDER}_and_embedded_images<={MAX_EMBEDDED_IMAGES_FOR_AUTO_RENDER}"
    return False, "native_text_and_embedded_images_only"


def _lines_from_paddle_result(result: Any) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    items = result if isinstance(result, list) else [result]
    for item in items:
        if item is None:
            continue
        data: Any = item
        if hasattr(item, "json") and isinstance(item.json, dict):
            data = item.json.get("res", item.json)
        elif hasattr(item, "keys"):
            data = dict(item)
        if not isinstance(data, dict):
            continue
        texts = data.get("rec_texts") or data.get("texts")
        scores = data.get("rec_scores") or data.get("scores")
        if texts is None:
            continue
        if scores is None:
            scores = [None] * len(texts)
        for t, s in zip(texts, scores):
            if t and str(t).strip():
                lines.append(
                    {
                        "text": str(t).strip(),
                        "score": float(s) if s is not None else None,
                    }
                )
    return lines


_OCR_ENGINE_CACHE: dict[str, Any] = {}


def _get_paddle_ocr(lang: str = "en") -> Any:
    """Reuse one PaddleOCR instance per lang (batch ingest would be too slow otherwise)."""
    if lang not in _OCR_ENGINE_CACHE:
        from paddleocr import PaddleOCR

        _OCR_ENGINE_CACHE[lang] = PaddleOCR(
            lang=lang,
            ocr_version="PP-OCRv5",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    return _OCR_ENGINE_CACHE[lang]


def _run_paddle_ocr(image_path: Path, lang: str = "en") -> OcrArtifact:
    ocr = _get_paddle_ocr(lang=lang)
    try:
        result = ocr.predict(str(image_path))
    except Exception:
        result = ocr.ocr(str(image_path))
    lines = _lines_from_paddle_result(result)
    full_text = "\n".join(line["text"] for line in lines)
    return OcrArtifact(
        engine="paddleocr",
        lang=lang,
        source_image=str(image_path),
        n_lines=len(lines),
        full_text=full_text,
        lines=lines,
    )


def build_page_artifact(
    pdf_path: Path | str,
    page: int,
    out_dir: Path | str,
    *,
    force_render_ocr: bool = False,
    run_ocr: bool = True,
    render_zoom: float = RENDER_ZOOM,
    project_root: Path | str | None = None,
) -> PageArtifact:
    """
    Create one page artifact under out_dir / <page_id>/.

    Args:
        pdf_path: any PDF (shareholder letter or similar)
        page: 1-based page number
        out_dir: root folder for page artifacts
        force_render_ocr: always rasterize + OCR even if heuristic says no
        run_ocr: if False, still may save render but skip OCR engine
        render_zoom: pixmap scale factor
        project_root: if set, image paths in JSON are relative to this root
    """
    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    project_root = Path(project_root).resolve() if project_root else None
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)
    if page < 1:
        raise ValueError("page must be 1-based (>=1)")

    doc = fitz.open(pdf_path)
    if page > doc.page_count:
        doc.close()
        raise ValueError(f"page {page} out of range (1..{doc.page_count})")

    pdf_name = pdf_path.name
    pid = _page_id(pdf_name, page)
    page_dir = out_dir / pid
    page_dir.mkdir(parents=True, exist_ok=True)

    p = doc[page - 1]
    native_text = p.get_text("text") or ""
    drawings = p.get_drawings()
    embedded = p.get_images(full=True)

    images: list[ImageArtifact] = []
    for i, img in enumerate(embedded):
        xref = img[0]
        try:
            info = doc.extract_image(xref)
        except Exception:
            continue
        ext = info.get("ext") or "bin"
        fig_id = f"{pid}__emb{i:02d}"
        img_path = page_dir / f"{fig_id}.{ext}"
        img_path.write_bytes(info["image"])
        images.append(
            ImageArtifact(
                figure_id=fig_id,
                source="embedded",
                path=str(img_path),
                width=info.get("width"),
                height=info.get("height"),
                ext=ext,
                bytes=len(info["image"]),
                xref=xref,
            )
        )

    trigger, reason = should_render_for_ocr(
        n_drawings=len(drawings),
        n_embedded_images=len(images),
        force=force_render_ocr,
    )

    ocr_art: OcrArtifact | None = None
    if trigger:
        render_path = page_dir / f"{pid}__render.png"
        mat = fitz.Matrix(render_zoom, render_zoom)
        pix = p.get_pixmap(matrix=mat, alpha=False)
        pix.save(str(render_path))
        images.append(
            ImageArtifact(
                figure_id=f"{pid}__render",
                source="page_render",
                path=str(render_path),
                width=pix.width,
                height=pix.height,
                ext="png",
                bytes=render_path.stat().st_size,
                xref=None,
            )
        )
        if run_ocr:
            ocr_art = _run_paddle_ocr(render_path)
            # store paths relative-friendly: keep absolute resolved later by writer
            ocr_art.source_image = str(render_path)

    doc.close()

    artifact = PageArtifact(
        schema_version="page_artifact.v1",
        pdf_name=pdf_name,
        pdf_stem=pdf_path.stem,
        page=page,
        page_id=pid,
        native_text=native_text,
        native_chars=len(native_text.strip()),
        n_embedded_images=len([im for im in images if im.source == "embedded"]),
        n_drawings=len(drawings),
        render_triggered=trigger,
        render_reason=reason if trigger else None,
        images=images,
        ocr=ocr_art,
    )

    def _rel(p: str) -> str:
        path = Path(p).resolve()
        if project_root is not None:
            try:
                return str(path.relative_to(project_root))
            except ValueError:
                pass
        try:
            return str(path.relative_to(Path.cwd().resolve()))
        except ValueError:
            return str(path)

    payload = artifact.to_dict()
    for im in payload["images"]:
        im["path"] = _rel(im["path"])
    if payload["ocr"] is not None:
        payload["ocr"]["source_image"] = _rel(payload["ocr"]["source_image"])

    # Helps disambiguate same filename uploaded from different paths later
    payload["pdf_path_hash"] = _short_hash(pdf_path.resolve())

    out_json = page_dir / "page.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (page_dir / "native_text.txt").write_text(native_text, encoding="utf-8")
    if ocr_art and ocr_art.full_text:
        (page_dir / "ocr_text.txt").write_text(ocr_art.full_text + "\n", encoding="utf-8")

    return artifact
