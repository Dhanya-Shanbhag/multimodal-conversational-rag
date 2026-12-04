"""
OCR probe: run PaddleOCR on ONE saved figure from the extract probe.

Purpose: verify figure text quality before wiring OCR into full ingest.
Does not caption, chunk, embed, or index.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Skip slow model-host connectivity check on import (local-only workflow).
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "artifacts" / "ingest" / "probe" / "capgemini_p1_img0.png"
OUT_DIR = ROOT / "artifacts" / "ingest" / "probe"
OUT_JSON = OUT_DIR / "capgemini_p1_img0_ocr.json"
OUT_TXT = OUT_DIR / "capgemini_p1_img0_ocr.txt"


def _lines_from_result(result) -> list[dict]:
    """Normalize PaddleOCR 3.x predict/ocr output into [{text, score}, ...]."""
    lines: list[dict] = []

    # predict() often returns a list of result objects / dict-like items
    items = result if isinstance(result, list) else [result]
    for item in items:
        if item is None:
            continue

        # OCRResult may expose .json / dict keys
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
            continue

        # Older nested list format: [[[box], (text, score)], ...]
        for block in data.get("ocr") or []:
            if not block:
                continue
            for row in block:
                if isinstance(row, (list, tuple)) and len(row) >= 2:
                    rec = row[1]
                    if isinstance(rec, (list, tuple)) and len(rec) >= 1:
                        text = str(rec[0]).strip()
                        score = float(rec[1]) if len(rec) > 1 else None
                        if text:
                            lines.append({"text": text, "score": score})

    return lines


def main() -> int:
    if not IMAGE.exists():
        print(f"Missing image: {IMAGE}", file=sys.stderr)
        print("Run the extract probe first.", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # English letter figures; disable extra doc modules for a lean probe.
    ocr = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    # Prefer predict() on PaddleOCR 3.x; fall back to ocr() if needed.
    try:
        result = ocr.predict(str(IMAGE))
    except Exception:
        result = ocr.ocr(str(IMAGE))

    lines = _lines_from_result(result)
    full_text = "\n".join(line["text"] for line in lines)

    payload = {
        "image": str(IMAGE.relative_to(ROOT)),
        "engine": "paddleocr",
        "lang": "en",
        "n_lines": len(lines),
        "lines": lines,
        "full_text": full_text,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    OUT_TXT.write_text(full_text + ("\n" if full_text else ""), encoding="utf-8")

    print(f"Wrote {OUT_JSON.relative_to(ROOT)}")
    print(f"Wrote {OUT_TXT.relative_to(ROOT)}")
    print(f"n_lines={len(lines)}")
    print("--- OCR TEXT ---")
    print(full_text if full_text else "(no text detected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
