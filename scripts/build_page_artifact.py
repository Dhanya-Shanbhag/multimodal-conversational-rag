"""
CLI: build one generic page artifact for any PDF.

Example:
  python scripts/build_page_artifact.py --pdf "data/Q1FY26 Duolingo 3-31-26 Shareholder Letter vF.pdf" --page 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingest.page_artifact import build_page_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description="Build one page ingest artifact")
    parser.add_argument("--pdf", required=True, help="Path to PDF (any shareholder-style doc)")
    parser.add_argument("--page", type=int, required=True, help="1-based page number")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "artifacts" / "ingest" / "pages"),
        help="Directory for page artifacts",
    )
    parser.add_argument(
        "--force-render-ocr",
        action="store_true",
        help="Always render page + OCR (ignore chart heuristic)",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="Skip PaddleOCR even if render is triggered",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.is_absolute():
        pdf_path = (ROOT / pdf_path).resolve()

    art = build_page_artifact(
        pdf_path=pdf_path,
        page=args.page,
        out_dir=args.out_dir,
        force_render_ocr=args.force_render_ocr,
        run_ocr=not args.no_ocr,
        project_root=ROOT,
    )

    summary = {
        "page_id": art.page_id,
        "pdf_name": art.pdf_name,
        "page": art.page,
        "native_chars": art.native_chars,
        "n_embedded_images": art.n_embedded_images,
        "n_drawings": art.n_drawings,
        "render_triggered": art.render_triggered,
        "render_reason": art.render_reason,
        "ocr_lines": art.ocr.n_lines if art.ocr else 0,
        "out": str(Path(args.out_dir) / art.page_id / "page.json"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
