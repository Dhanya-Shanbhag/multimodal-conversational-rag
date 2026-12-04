"""
OCR probe: render Duolingo shareholder letter page 3 → PNG → PaddleOCR.

Why this page: metrics/highlights with vector drawings; native embedded
images alone miss chart text. Tests the page-render + OCR path.
Does not caption, chunk, embed, or index.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import fitz
from paddleocr import PaddleOCR

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "Q1FY26 Duolingo 3-31-26 Shareholder Letter vF.pdf"
OUT_DIR = ROOT / "artifacts" / "ingest" / "probe"
PAGE_INDEX = 2  # 0-based → page 3
RENDER_ZOOM = 2.0  # 2x for sharper OCR on chart labels


def _lines_from_result(result) -> list[dict]:
    lines: list[dict] = []
    items = result if isinstance(result, list) else [result]
    for item in items:
        if item is None:
            continue
        data = item
        if hasattr(item, "json") and isinstance(item.json, dict):
            data = item.json.get("res", item.json)
        elif hasattr(item, "keys"):
            data = dict(item)
        if not isinstance(data, dict):
            continue

        texts = data.get("rec_texts") or data.get("texts")
        scores = data.get("rec_scores") or data.get("scores")
        if texts is not None:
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


def render_page(pdf_path: Path, page_index: int, out_png: Path, zoom: float) -> dict:
    doc = fitz.open(pdf_path)
    page = doc[page_index]
    native_text = page.get_text("text") or ""
    n_images = len(page.get_images(full=True))
    n_drawings = len(page.get_drawings())
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(out_png))
    meta = {
        "pdf": pdf_path.name,
        "page": page_index + 1,
        "zoom": zoom,
        "png_width": pix.width,
        "png_height": pix.height,
        "native_chars": len(native_text.strip()),
        "n_embedded_images": n_images,
        "n_drawings": n_drawings,
        "native_text_preview": native_text.strip()[:400].replace("\n", " | "),
    }
    doc.close()
    return meta


def main() -> int:
    if not PDF.exists():
        print(f"Missing PDF: {PDF}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_png = OUT_DIR / "duolingo_p3_render.png"
    out_json = OUT_DIR / "duolingo_p3_ocr.json"
    out_txt = OUT_DIR / "duolingo_p3_ocr.txt"
    out_render_meta = OUT_DIR / "duolingo_p3_render.json"

    render_meta = render_page(PDF, PAGE_INDEX, out_png, RENDER_ZOOM)
    out_render_meta.write_text(json.dumps(render_meta, indent=2), encoding="utf-8")
    print(f"Wrote {out_png.relative_to(ROOT)}")
    print(json.dumps(render_meta, indent=2))

    ocr = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    try:
        result = ocr.predict(str(out_png))
    except Exception:
        result = ocr.ocr(str(out_png))

    lines = _lines_from_result(result)
    full_text = "\n".join(line["text"] for line in lines)
    payload = {
        "image": str(out_png.relative_to(ROOT)),
        "engine": "paddleocr",
        "lang": "en",
        "source": "page_render",
        "render": render_meta,
        "n_lines": len(lines),
        "lines": lines,
        "full_text": full_text,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_txt.write_text(full_text + ("\n" if full_text else ""), encoding="utf-8")

    print(f"Wrote {out_json.relative_to(ROOT)}")
    print(f"Wrote {out_txt.relative_to(ROOT)}")
    print(f"n_lines={len(lines)}")
    print("--- OCR TEXT ---")
    print(full_text if full_text else "(no text detected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
