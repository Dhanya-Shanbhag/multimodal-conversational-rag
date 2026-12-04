"""
Batch ingest: build page artifacts for every page of every PDF under data/.

Generic — any shareholder-style PDFs dropped into data/ are processed the same way.
Does not chunk, embed, caption, or index.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingest.page_artifact import build_page_artifact


def iter_pdfs(data_dir: Path) -> list[Path]:
    return sorted(data_dir.glob("*.pdf"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest all PDF pages to page artifacts")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "ingest" / "pages"))
    parser.add_argument(
        "--force-render-ocr",
        action="store_true",
        help="OCR-render every page (slow; default uses chart heuristic)",
    )
    parser.add_argument("--no-ocr", action="store_true", help="Skip PaddleOCR entirely")
    parser.add_argument(
        "--pdf",
        action="append",
        default=None,
        help="Optional: limit to one or more PDF filenames (repeatable)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = iter_pdfs(data_dir)
    if args.pdf:
        wanted = set(args.pdf)
        pdfs = [p for p in pdfs if p.name in wanted]
        missing = wanted - {p.name for p in pdfs}
        if missing:
            print(f"WARNING: PDFs not found in data/: {sorted(missing)}", file=sys.stderr)

    if not pdfs:
        print(f"No PDFs found in {data_dir}", file=sys.stderr)
        return 1

    started = time.perf_counter()
    records: list[dict] = []
    errors: list[dict] = []

    for pdf_path in pdfs:
        doc = fitz.open(pdf_path)
        n_pages = doc.page_count
        doc.close()
        print(f"=== {pdf_path.name} ({n_pages} pages) ===", flush=True)

        for page in range(1, n_pages + 1):
            t0 = time.perf_counter()
            try:
                art = build_page_artifact(
                    pdf_path=pdf_path,
                    page=page,
                    out_dir=out_dir,
                    force_render_ocr=args.force_render_ocr,
                    run_ocr=not args.no_ocr,
                    project_root=ROOT,
                )
                elapsed = round(time.perf_counter() - t0, 2)
                rec = {
                    "pdf_name": art.pdf_name,
                    "page": art.page,
                    "page_id": art.page_id,
                    "native_chars": art.native_chars,
                    "n_embedded_images": art.n_embedded_images,
                    "n_drawings": art.n_drawings,
                    "render_triggered": art.render_triggered,
                    "render_reason": art.render_reason,
                    "ocr_lines": art.ocr.n_lines if art.ocr else 0,
                    "seconds": elapsed,
                    "ok": True,
                }
                records.append(rec)
                print(
                    f"  p{page:02d}: chars={art.native_chars} "
                    f"emb={art.n_embedded_images} draw={art.n_drawings} "
                    f"render={art.render_triggered} ocr_lines={rec['ocr_lines']} "
                    f"({elapsed}s)",
                    flush=True,
                )
            except Exception as e:
                elapsed = round(time.perf_counter() - t0, 2)
                err = {
                    "pdf_name": pdf_path.name,
                    "page": page,
                    "ok": False,
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                    "seconds": elapsed,
                }
                errors.append(err)
                records.append(
                    {
                        "pdf_name": pdf_path.name,
                        "page": page,
                        "ok": False,
                        "error": str(e),
                        "seconds": elapsed,
                    }
                )
                print(f"  p{page:02d}: FAILED {e}", flush=True)

    total_s = round(time.perf_counter() - started, 2)
    ok = [r for r in records if r.get("ok")]
    render_pages = [r for r in ok if r.get("render_triggered")]
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "force_render_ocr": args.force_render_ocr,
        "ocr_enabled": not args.no_ocr,
        "n_pdfs": len(pdfs),
        "pdfs": [p.name for p in pdfs],
        "n_pages_total": len(records),
        "n_pages_ok": len(ok),
        "n_pages_failed": len(errors),
        "n_pages_render_ocr": len(render_pages),
        "total_native_chars": sum(r.get("native_chars", 0) for r in ok),
        "total_embedded_images": sum(r.get("n_embedded_images", 0) for r in ok),
        "total_ocr_lines": sum(r.get("ocr_lines", 0) for r in ok),
        "total_seconds": total_s,
        "pages": records,
        "errors": errors,
    }

    manifest_dir = ROOT / "artifacts" / "ingest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "pages_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== SUMMARY ===", flush=True)
    print(json.dumps({k: manifest[k] for k in manifest if k not in ("pages", "errors")}, indent=2))
    print(f"Wrote {manifest_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
