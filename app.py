"""
Interactive Gradio UI — Multi-Turn Conversational RAG.

Local:
  $env:DATABASE_URL = "postgresql://USER:PASSWORD@localhost:5432/multimodal_rag"
  .\\.venv\\Scripts\\python.exe scripts\\init_conversation_db.py
  .\\.venv\\Scripts\\python.exe app.py

Hugging Face Spaces:
  - Space SDK = Gradio, app_file = app.py
  - Commit artifacts/chroma/v1 (+ optional ui_previews)
  - Secrets: GROQ_API_KEY (or OPENAI_API_KEY), DATABASE_URL (hosted Postgres)
  - Ollama fallback only works where Ollama is reachable (not on typical Spaces)
  - Message retention cleanup is opportunistic (no cron on Spaces)
"""
from __future__ import annotations

# ZeroGPU Spaces: must import before any CUDA/torch stack.
try:
    import spaces
except ImportError:  # local / non-Spaces
    class _SpacesStub:  # noqa: D101
        @staticmethod
        def GPU(*_args, **_kwargs):
            def _decorator(fn):
                return fn

            if _args and callable(_args[0]) and not _kwargs:
                return _args[0]
            return _decorator

    spaces = _SpacesStub()  # type: ignore[assignment]

import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import yaml
from sentence_transformers import CrossEncoder, SentenceTransformer


def _torch_device() -> str:
    """
    Always CPU for embed/rerank.

    On ZeroGPU, putting these on cuda + @spaces.GPU burns the tiny free daily
    GPU quota (minutes). The models are small enough for CPU; answers use Groq.
    """
    return "cpu"

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.conversation.config import ConversationConfig  # noqa: E402
from src.conversation.orchestrator import ConversationalOrchestrator  # noqa: E402
from src.conversation.store import ConversationStore, resolve_database_url  # noqa: E402
from src.generate.answer import (  # noqa: E402
    AskConfig,
    REFUSAL_TEXT,
    ask,
)
from src.generate.grounding import GroundingConfig  # noqa: E402
from src.generate.ollama_client import DEFAULT_HOST, DEFAULT_MODEL  # noqa: E402
from src.generate.openai_client import (  # noqa: E402
    DEFAULT_OPENAI_COMPAT_BASE_URL,
    DEFAULT_OPENAI_COMPAT_MODEL,
    is_cloud_rate_limit_error,
)
from src.index.embed_index import IndexConfig  # noqa: E402
from src.retrieve.rerank import RetrieveRerankConfig  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "v1.yaml"
CHROMA_DIR = ROOT / "artifacts" / "chroma" / "v1"
INGEST_PAGES = ROOT / "artifacts" / "ingest" / "pages"
UI_PREVIEWS = ROOT / "artifacts" / "ui_previews"
DATA_DIR = ROOT / "data"

BACKEND_CLOUD = "Cloud API (OpenAI-compatible)"
BACKEND_OLLAMA = "Local Ollama"

EXAMPLE_QUESTIONS = [
    "What were Duolingo daily active users (DAUs) in Q1 2026?",
    "What Capgemini revenue growth at constant exchange rates was reported for 2025?",
    "What was Tesla's automotive revenue in Q1 2026?",
]


@dataclass(frozen=True)
class CorpusPage:
    key: str
    label: str
    suggested_question: str
    ingest_render: Path | None
    pdf_name: str
    page_index: int


CORPUS_PAGES: list[CorpusPage] = [
    CorpusPage(
        key="duolingo_p3",
        label="Duolingo - Q1 highlights (p.3)",
        suggested_question="What were Duolingo daily active users (DAUs) in Q1 2026?",
        ingest_render=INGEST_PAGES
        / "q1fy26_duolingo_3_31_26_shareholder_letter_vf__p0003"
        / "q1fy26_duolingo_3_31_26_shareholder_letter_vf__p0003__render.png",
        pdf_name="Q1FY26 Duolingo 3-31-26 Shareholder Letter vF.pdf",
        page_index=2,
    ),
    CorpusPage(
        key="duolingo_p8",
        label="Duolingo - product / metrics (p.8)",
        suggested_question="How many paid subscribers did Duolingo have at period end in Q1 2026?",
        ingest_render=INGEST_PAGES
        / "q1fy26_duolingo_3_31_26_shareholder_letter_vf__p0008"
        / "q1fy26_duolingo_3_31_26_shareholder_letter_vf__p0008__render.png",
        pdf_name="Q1FY26 Duolingo 3-31-26 Shareholder Letter vF.pdf",
        page_index=7,
    ),
    CorpusPage(
        key="duolingo_p16",
        label="Duolingo - financial tables (p.16)",
        suggested_question="What was Duolingo revenue in Q1 2026?",
        ingest_render=INGEST_PAGES
        / "q1fy26_duolingo_3_31_26_shareholder_letter_vf__p0016"
        / "q1fy26_duolingo_3_31_26_shareholder_letter_vf__p0016__render.png",
        pdf_name="Q1FY26 Duolingo 3-31-26 Shareholder Letter vF.pdf",
        page_index=15,
    ),
    CorpusPage(
        key="capgemini_p4",
        label="Capgemini - letter page (p.4)",
        suggested_question=(
            "What Capgemini revenue growth at constant exchange rates "
            "was reported for 2025?"
        ),
        ingest_render=INGEST_PAGES
        / "capgemini_2026_07_10_letter_to_shareholders_2026__p0004"
        / "capgemini_2026_07_10_letter_to_shareholders_2026__p0004__render.png",
        pdf_name="Capgemini_-_2026-07-10_-_Letter_to_Shareholders_2026.pdf",
        page_index=3,
    ),
    CorpusPage(
        key="capgemini_p6",
        label="Capgemini - closing page (p.6)",
        suggested_question="By when did Capgemini commit to becoming a Net Zero company?",
        ingest_render=INGEST_PAGES
        / "capgemini_2026_07_10_letter_to_shareholders_2026__p0006"
        / "capgemini_2026_07_10_letter_to_shareholders_2026__p0006__render.png",
        pdf_name="Capgemini_-_2026-07-10_-_Letter_to_Shareholders_2026.pdf",
        page_index=5,
    ),
]


def _load_yaml() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _conversation_config(cfg: dict[str, Any]) -> ConversationConfig:
    c = cfg.get("conversation") or {}
    return ConversationConfig(
        max_history_turns=int(c.get("max_history_turns") or 10),
        rewrite_enabled=bool(c.get("rewrite_enabled", True)),
        retention_hours=float(c.get("retention_hours") if c.get("retention_hours") is not None else 24.0),
        cleanup_interval_minutes=float(
            c.get("cleanup_interval_minutes")
            if c.get("cleanup_interval_minutes") is not None
            else 15.0
        ),
    )


def _build_ask_config(backend_label: str, cfg: dict[str, Any] | None = None) -> AskConfig:
    cfg = cfg if cfg is not None else _load_yaml()
    idx = cfg.get("index") or {}
    ret = cfg.get("retrieve") or {}
    gnd = cfg.get("grounding") or {}
    gen = cfg.get("generate") or {}

    chroma = Path(idx.get("chroma_dir") or CHROMA_DIR)
    if not chroma.is_absolute():
        chroma = ROOT / chroma

    from src.generate.answer import PROVIDER_OLLAMA, PROVIDER_OPENAI_COMPAT

    provider = (
        PROVIDER_OPENAI_COMPAT if backend_label == BACKEND_CLOUD else PROVIDER_OLLAMA
    )
    return AskConfig(
        retrieve=RetrieveRerankConfig(
            index=IndexConfig(
                embed_model=idx.get("embed_model") or "BAAI/bge-small-en-v1.5",
                collection_name=idx.get("collection_name") or "multimodal_rag_v1",
                chroma_dir=chroma,
            ),
            rerank_model=ret.get("rerank_model")
            or "cross-encoder/ms-marco-MiniLM-L-6-v2",
            candidate_k=int(ret.get("candidate_k") or 30),
            final_k=int(ret.get("final_k") or 5),
        ),
        grounding=GroundingConfig(
            min_top1_rerank=float(gnd.get("min_top1_rerank") or 1.0),
            min_top3_avg_rerank=float(gnd.get("min_top3_avg_rerank") or 0.0),
        ),
        llm_provider=provider,
        ollama_model=gen.get("ollama_model") or DEFAULT_MODEL,
        ollama_host=gen.get("ollama_host") or DEFAULT_HOST,
        openai_model=gen.get("openai_model") or DEFAULT_OPENAI_COMPAT_MODEL,
        openai_base_url=gen.get("openai_base_url") or DEFAULT_OPENAI_COMPAT_BASE_URL,
        temperature=float(
            gen.get("temperature") if gen.get("temperature") is not None else 0.1
        ),
        stream_llm=bool(gen.get("stream_llm", True)),
    )


def _render_pdf_page(pdf_path: Path, page_index: int, out_path: Path, zoom: float = 1.5) -> bool:
    try:
        import fitz
    except ImportError:
        return False
    if not pdf_path.is_file():
        return False
    try:
        doc = fitz.open(pdf_path)
        if page_index < 0 or page_index >= len(doc):
            doc.close()
            return False
        page = doc.load_page(page_index)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_path))
        doc.close()
        return out_path.is_file()
    except Exception:  # noqa: BLE001
        return False


def ensure_ui_previews() -> list[tuple[str, str]]:
    UI_PREVIEWS.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, str]] = []
    for page in CORPUS_PAGES:
        dest = UI_PREVIEWS / f"{page.key}.png"
        if not dest.is_file():
            copied = False
            if page.ingest_render and page.ingest_render.is_file():
                shutil.copy2(page.ingest_render, dest)
                copied = dest.is_file()
            if not copied:
                _render_pdf_page(DATA_DIR / page.pdf_name, page.page_index, dest)
        if dest.is_file():
            items.append((str(dest), page.label))
    return items


def _fmt_score(val: Any) -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):.4f}"
    except (TypeError, ValueError):
        return str(val)


def _chunks_markdown(result: dict[str, Any]) -> str:
    cites = result.get("citations") or []
    if not cites:
        return "_No chunks retrieved._"
    lines = [
        "| # | PDF | Page | Source | Rerank |",
        "|---|-----|------|--------|--------|",
    ]
    for c in cites[:5]:
        src = c.get("type") or "—"
        src_l = str(src).lower()
        if "ocr" in src_l:
            src_disp = "OCR"
        elif src_l in ("native", "text", "pdf_text"):
            src_disp = "native"
        else:
            src_disp = str(src)
        lines.append(
            "| {tag} | {pdf} | {page} | {src} | {score} |".format(
                tag=c.get("tag") or "—",
                pdf=c.get("pdf_name") or "—",
                page=c.get("page") if c.get("page") is not None else "—",
                src=src_disp,
                score=_fmt_score(c.get("rerank_score")),
            )
        )
    und = result.get("understanding") or {}
    if und:
        lines.extend(
            [
                "",
                "### Query understanding",
                f"- classification: `{und.get('classification')}`",
                f"- retrieval_query: {und.get('retrieval_query')}",
            ]
        )
    return "\n".join(lines)


def _latency_markdown(result: dict[str, Any]) -> str:
    lat = result.get("latency_s") or {}
    rows = [
        ("Vector search", lat.get("vector_search_s")),
        ("Rerank", lat.get("rerank_s")),
        ("Grounding", lat.get("grounding_s")),
        ("LLM TTFT", lat.get("llm_ttft_s")),
        ("LLM total", lat.get("llm_total_s")),
        ("End-to-end", lat.get("total_s")),
    ]
    lines = ["| Stage | Seconds |", "|-------|---------|"]
    for name, val in rows:
        lines.append(f"| {name} | {_fmt_score(val)} |")
    provider = result.get("llm_provider") or "—"
    model = result.get("llm_model") or result.get("ollama_model") or "—"
    lines.append("")
    lines.append(f"_Backend:_ `{provider}` · _Model:_ `{model}`")
    return "\n".join(lines)


def _assistant_text(result: dict[str, Any], *, banner: str | None = None) -> str:
    parts: list[str] = []
    if banner:
        parts.append(banner)
    refused = bool(result.get("refused"))
    if refused:
        parts.append(f"**Refusal (grounding gate)** — {(result.get('answer') or REFUSAL_TEXT)}")
    else:
        parts.append(result.get("answer") or "")
    und = result.get("understanding") or {}
    if und.get("classification"):
        parts.append(
            f"\n\n_Understood as `{und.get('classification')}` · "
            f"retrieved with:_ {und.get('retrieval_query')}"
        )
    return "\n".join(parts).strip()


def _history_from_store(store: ConversationStore, session_id: str) -> list[dict[str, str]]:
    rows = store.get_recent_messages(session_id, limit=200)
    return [{"role": m.role, "content": m.content} for m in rows if m.role in ("user", "assistant")]


class Pipeline:
    def __init__(self) -> None:
        self.cfg_yaml = _load_yaml()
        self.conv_cfg = _conversation_config(self.cfg_yaml)
        ask_cfg = _build_ask_config(BACKEND_OLLAMA, self.cfg_yaml)
        chroma = ask_cfg.retrieve.index.chroma_dir
        if not chroma.exists():
            raise FileNotFoundError(
                f"Missing Chroma index at {chroma}. "
                "For Spaces, commit/upload artifacts/chroma/v1."
            )
        device = _torch_device()
        print(
            f"Loading embed + rerank models (index={chroma}, device={device})...",
            flush=True,
        )
        self.embed_model = SentenceTransformer(
            ask_cfg.retrieve.index.embed_model,
            device=device,
        )
        self.reranker = CrossEncoder(
            ask_cfg.retrieve.rerank_model,
            device=device,
        )

        # Conversational persistence (required for multi-turn UI).
        db_url = resolve_database_url()
        self.store = ConversationStore(db_url, config=self.conv_cfg)
        self.store.apply_schema()
        print("Postgres conversation schema ready.", flush=True)

        self._default_backend = (
            BACKEND_CLOUD
            if (os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY"))
            and not os.environ.get("OLLAMA_HOST")
            else BACKEND_OLLAMA
        )
        if os.environ.get("SPACE_ID") and (
            os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
        ):
            self._default_backend = BACKEND_CLOUD
        self.cloud_rate_limited = False
        self.gallery_items = ensure_ui_previews()
        print(
            f"Ready. Default backend: {self._default_backend}; "
            f"gallery pages: {len(self.gallery_items)}",
            flush=True,
        )

    def _orchestrator(self, backend: str) -> ConversationalOrchestrator:
        return ConversationalOrchestrator(
            self.store,
            ask_config=_build_ask_config(backend, self.cfg_yaml),
            conversation_config=self.conv_cfg,
            embed_model=self.embed_model,
            reranker=self.reranker,
        )

    def new_session(self) -> tuple[str, list, str, str, str]:
        sid = self.store.create_session()
        return sid, [], "", "", f"New session `{sid}`"

    def resume_session(
        self, resume_id: str
    ) -> tuple[str, list, str, str, str]:
        rid = (resume_id or "").strip()
        if not rid:
            return "", [], "", "", "Enter a session ID to resume."
        try:
            uuid.UUID(rid)
        except ValueError:
            return "", [], "", "", "Invalid session ID (expected UUID)."
        try:
            if not self.store.session_exists(rid):
                # Create empty session with that ID so refresh/resume still works
                # after retention wipe — or report missing.
                return (
                    "",
                    [],
                    "",
                    "",
                    f"Session `{rid}` not found (expired by retention or never created).",
                )
            hist = _history_from_store(self.store, rid)
            return rid, hist, "", "", f"Resumed session `{rid}` ({len(hist)} messages)."
        except Exception as e:  # noqa: BLE001
            return "", [], "", "", f"Database error while resuming: `{type(e).__name__}: {e}`"

    def chat(
        self,
        message: str,
        history: list[dict[str, str]] | None,
        session_id: str,
        backend: str,
    ) -> tuple[list[dict[str, str]], str, str, str, str, Any]:
        """
        Returns: chatbot, session_id, chunks_md, latency_md, status_md, backend_update
        """
        history = list(history or [])
        q = (message or "").strip()
        if not q:
            return history, session_id or "", "", "", "Enter a question.", gr.update()

        backend = backend or self._default_backend
        banner: str | None = None
        backend_update: Any = gr.update()

        if backend == BACKEND_CLOUD and self.cloud_rate_limited:
            backend = BACKEND_OLLAMA
            banner = (
                "Cloud daily/minute limit already hit this process — "
                "using Local Ollama."
            )
            backend_update = gr.update(value=BACKEND_OLLAMA)

        try:
            sid = self.store.ensure_session(session_id or None)
        except Exception as e:  # noqa: BLE001
            err = f"Database unavailable: `{type(e).__name__}: {e}`"
            history = history + [
                {"role": "user", "content": q},
                {"role": "assistant", "content": err},
            ]
            return history, session_id or "", "", "", err, gr.update()

        orch = self._orchestrator(backend)
        try:
            turn = orch.run_turn(q, session_id=sid)
        except Exception as e:  # noqa: BLE001
            if backend == BACKEND_CLOUD and is_cloud_rate_limit_error(e):
                self.cloud_rate_limited = True
                banner = (
                    "Cloud API limit reached — switching to Local Ollama…"
                )
                backend_update = gr.update(value=BACKEND_OLLAMA)
                try:
                    recent = self.store.get_recent_messages(sid, limit=1)
                    user_already = bool(
                        recent
                        and recent[-1].role == "user"
                        and recent[-1].content == q
                    )
                    turn = self._orchestrator(BACKEND_OLLAMA).run_turn(
                        q,
                        session_id=sid,
                        persist_user=not user_already,
                    )
                except Exception as e2:  # noqa: BLE001
                    err = (
                        f"{banner}\n\nBackup failed: `{type(e2).__name__}: {e2}`"
                    )
                    hist = _history_from_store(self.store, sid)
                    if not hist or hist[-1].get("content") != q:
                        hist = hist + [{"role": "user", "content": q}]
                    hist = hist + [{"role": "assistant", "content": err}]
                    return hist, sid, "", "", err, backend_update
            else:
                err = f"`{type(e).__name__}: {e}`"
                hist = _history_from_store(self.store, sid)
                if not any(
                    m.get("content") == q and m.get("role") == "user" for m in hist[-2:]
                ):
                    hist = hist + [{"role": "user", "content": q}]
                hist = hist + [{"role": "assistant", "content": err}]
                return hist, sid, "", "", err, gr.update()

        result = turn.ask_result
        # Reload from DB so UI matches persisted session (refresh-safe).
        hist = _history_from_store(self.store, turn.session_id)
        # If banner needed and last assistant is plain answer, prepend note in status only.
        status = (
            f"session `{turn.session_id}` · "
            f"{(result.get('understanding') or {}).get('classification', '—')}"
        )
        if banner:
            status = f"{banner} | {status}"
        return (
            hist,
            turn.session_id,
            _chunks_markdown(result),
            _latency_markdown(result),
            status,
            backend_update,
        )

    def on_gallery_select(self, evt: gr.SelectData) -> str:
        idx = int(evt.index) if evt is not None else -1
        if 0 <= idx < len(CORPUS_PAGES):
            return CORPUS_PAGES[idx].suggested_question
        return ""

    def open_corpus_preview(
        self, evt: gr.SelectData
    ) -> tuple[str, Any, Any, Any]:
        """Fill starter question + show full-page preview (custom lightbox)."""
        idx = int(evt.index) if evt is not None else -1
        question = ""
        image_path = None
        if 0 <= idx < len(CORPUS_PAGES):
            question = CORPUS_PAGES[idx].suggested_question
        if 0 <= idx < len(self.gallery_items):
            image_path = self.gallery_items[idx][0]
        if not image_path:
            return question, gr.update(), gr.update(), gr.update()
        return (
            question,
            gr.update(visible=False),  # thumbnail strip
            gr.update(visible=True),  # preview panel
            gr.update(value=image_path),
        )

    def close_corpus_preview(self) -> tuple[Any, Any, Any]:
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(value=None),
        )


APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Source+Sans+3:wght@400;500;600;700&display=swap');

:root {
  --sr-ink: #0b1f33;
  --sr-muted: #4a5d73;
  --sr-accent: #1b4f72;
  --sr-accent-hover: #143d59;
  --sr-line: #b8c9da;
  --sr-card: #ffffff;
  --sr-rail: #e8f1f8;
  --sr-gallery-bg: #dfeaf4;
}

.gradio-container {
  max-width: 1180px !important;
  margin: 0 auto !important;
  font-family: "Source Sans 3", "Segoe UI", sans-serif !important;
  color: var(--sr-ink) !important;
}

.gradio-container,
.gradio-container .main,
.gradio-container .wrap {
  background: transparent !important;
}

body {
  background:
    radial-gradient(900px 420px at 0% 0%, #9ec5e8 0%, transparent 55%),
    radial-gradient(700px 380px at 100% 10%, #c5dcf0 0%, transparent 50%),
    linear-gradient(165deg, #d4e4f4 0%, #eaf2f9 42%, #f3f7fb 100%) !important;
}

footer { display: none !important; }

/* Colored brand band */
.sr-hero {
  background: linear-gradient(120deg, #0f3a5c 0%, #1b4f72 48%, #2e6f9e 100%) !important;
  color: #f5f9fc !important;
  border-radius: 14px !important;
  padding: 1.25rem 1.35rem 1.15rem 1.35rem !important;
  margin-bottom: 1.05rem !important;
  border: none !important;
  box-shadow: 0 8px 24px rgba(15, 58, 92, 0.22) !important;
}
.sr-hero h1 {
  font-family: "Fraunces", Georgia, serif !important;
  font-size: 2.05rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.02em !important;
  color: #ffffff !important;
  margin: 0 0 0.4rem 0 !important;
  line-height: 1.15 !important;
}
.sr-hero p {
  margin: 0 !important;
  color: #d4e6f5 !important;
  font-size: 1.02rem !important;
  max-width: 48rem;
  line-height: 1.45 !important;
}

/* Workspace: one left card + one right card, equal height, flush tops/bottoms */
.sr-workspace {
  align-items: stretch !important;
  gap: 0.85rem !important;
  margin: 0 !important;
}
.sr-main-col,
.sr-side-col {
  display: flex !important;
  flex-direction: column !important;
  align-self: stretch !important;
  height: auto !important;
  min-height: 100% !important;
}

/* Main chat = white; side controls = one light-blue card */
.sr-panel {
  background: var(--sr-card) !important;
  border: 1px solid var(--sr-line) !important;
  border-radius: 12px !important;
  padding: 0.85rem 0.95rem !important;
  box-shadow: 0 2px 10px rgba(27, 79, 114, 0.07) !important;
  flex: 1 1 auto !important;
  display: flex !important;
  flex-direction: column !important;
  box-sizing: border-box !important;
}
.sr-side-panel {
  background: var(--sr-rail) !important;
  border: 1px solid #c5d7e8 !important;
  border-radius: 12px !important;
  padding: 0.85rem 0.95rem !important;
  box-shadow: 0 2px 8px rgba(27, 79, 114, 0.05) !important;
  flex: 1 1 auto !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 0.55rem !important;
  box-sizing: border-box !important;
  height: 100% !important;
}
.sr-side-divider {
  height: 1px !important;
  background: #c5d7e8 !important;
  margin: 0.35rem 0 0.45rem 0 !important;
  border: none !important;
}
.sr-side-section-grow {
  flex: 1 1 auto !important;
  display: flex !important;
  flex-direction: column !important;
}
.sr-rail {
  background: transparent !important;
  border: none !important;
  border-radius: 0 !important;
  padding: 0 !important;
  box-shadow: none !important;
}
.sr-rail-title {
  font-size: 0.78rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  color: #2a5f86 !important;
  margin: 0 0 0.55rem 0 !important;
}
.sr-status p, .sr-status {
  font-size: 0.92rem !important;
  color: var(--sr-muted) !important;
}

.sr-chat .bubble-wrap,
.sr-chat [data-testid="bot"],
.sr-chat [data-testid="user"] {
  font-size: 0.98rem !important;
}

.sr-send button {
  min-height: 46px !important;
  background: var(--sr-accent) !important;
  border: none !important;
  color: #fff !important;
  font-weight: 600 !important;
}
.sr-send button:hover {
  background: var(--sr-accent-hover) !important;
}

.sr-ghost button {
  background: #ffffff !important;
  border: 1px solid #8fb0cc !important;
  color: #143d59 !important;
  font-weight: 600 !important;
}
.sr-ghost button:hover {
  background: #d6e7f5 !important;
}

.sr-gallery-wrap {
  background: linear-gradient(180deg, #cfe0f0 0%, #e7f0f8 100%) !important;
  border: 1px solid #9ebbd3 !important;
  border-radius: 12px !important;
  padding: 0.9rem 1rem !important;
  box-shadow: 0 2px 10px rgba(27, 79, 114, 0.08) !important;
  margin-top: 0.85rem !important;
}
.sr-section-label {
  font-family: "Fraunces", Georgia, serif !important;
  font-size: 1.15rem !important;
  font-weight: 600 !important;
  margin: 0.25rem 0 0.3rem 0 !important;
  color: #0f3a5c !important;
}
.sr-section-help {
  color: #3d5f7a !important;
  font-size: 0.92rem !important;
  margin: 0 0 0.65rem 0 !important;
}
.sr-preview-panel {
  margin-top: 0.35rem !important;
}
.sr-preview-panel img {
  max-height: 70vh !important;
  object-fit: contain !important;
}

.sr-panel label,
.sr-panel .label-wrap span,
.sr-rail label,
.sr-rail .label-wrap span {
  font-size: 0.86rem !important;
  font-weight: 600 !important;
  color: var(--sr-muted) !important;
}

/* Hide upload only — keep preview / close / fullscreen controls visible */
.sr-gallery [data-testid="upload-button"],
.sr-gallery .upload-container,
.sr-gallery .upload-box,
.sr-gallery .image-frame.upload,
.sr-gallery button[aria-label*="Upload"],
.sr-gallery button[aria-label*="upload"],
.sr-gallery input[type="file"],
.sr-gallery .source-selection {
  display: none !important;
  pointer-events: none !important;
}
"""


def _build_theme() -> gr.themes.Base:
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.sky,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Source Sans 3"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
    ).set(
        button_primary_background_fill="#1b4f72",
        button_primary_background_fill_hover="#143d59",
        button_primary_text_color="#ffffff",
        block_title_text_weight="600",
        block_border_width="0px",
        block_shadow="none",
        body_text_color="#0b1f33",
        background_fill_primary="#eaf2f9",
        background_fill_secondary="#ffffff",
    )


def build_ui(pipeline: Pipeline) -> gr.Blocks:
    """
    Portfolio UI v2 — chat-first workspace.
    Legacy layout preserved in app_legacy_ui.py.
    """
    with gr.Blocks(title="Shareholder RAG — Conversational Demo") as demo:
        # --- Brand header (hero-level product signal) ---
        with gr.Column(elem_classes=["sr-hero"]):
            gr.Markdown(
                """
# Shareholder RAG
Grounded answers from shareholder PDFs — native text, chart OCR, reranked evidence, and a refusal gate.
Ask follow-ups in the same session; facts always come from retrieved documents.
"""
            )

        session_id = gr.State("")

        # --- Primary workspace: conversation left, controls/evidence right ---
        with gr.Row(equal_height=True, elem_classes=["sr-workspace"]):
            with gr.Column(scale=7, min_width=420, elem_classes=["sr-main-col"]):
                with gr.Column(elem_classes=["sr-panel"]):
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=460,
                        show_label=False,
                        placeholder="Your conversation will appear here.\nTry an example below, or browse a corpus page.",
                        elem_classes=["sr-chat"],
                    )
                    with gr.Row():
                        msg = gr.Textbox(
                            label="Ask a question",
                            placeholder="e.g. What were Duolingo DAUs in Q1 2026?  ·  follow up: and paid subscribers?",
                            lines=2,
                            scale=5,
                            # No autofocus — it scrolls the landing page past the header.
                            autofocus=False,
                        )
                        send_btn = gr.Button(
                            "Send",
                            variant="primary",
                            scale=1,
                            elem_classes=["sr-send"],
                        )
                    gr.Examples(
                        examples=[[q] for q in EXAMPLE_QUESTIONS],
                        inputs=[msg],
                        label="Try these (2 in-scope · 1 out-of-domain refusal)",
                    )

            with gr.Column(scale=4, min_width=300, elem_classes=["sr-side-col"]):
                # One side card (matches left chat card height/edges)
                with gr.Column(elem_classes=["sr-side-panel"]):
                    gr.Markdown('<p class="sr-rail-title">Session</p>')
                    session_box = gr.Textbox(
                        label="Session ID",
                        interactive=False,
                        info="Copy this to resume after refresh.",
                    )
                    with gr.Row():
                        new_btn = gr.Button("New chat", elem_classes=["sr-ghost"])
                    with gr.Row():
                        resume_in = gr.Textbox(
                            label="Resume ID",
                            placeholder="Paste a session UUID",
                            scale=3,
                        )
                        resume_btn = gr.Button("Resume", scale=1, elem_classes=["sr-ghost"])
                    status_md = gr.Markdown(
                        value="_Ready._",
                        elem_classes=["sr-status"],
                    )

                    gr.HTML('<div class="sr-side-divider"></div>')

                    gr.Markdown('<p class="sr-rail-title">Model</p>')
                    backend = gr.Dropdown(
                        label="LLM backend",
                        choices=[BACKEND_CLOUD, BACKEND_OLLAMA],
                        value=pipeline._default_backend,
                        info="Cloud is fast for demos. Local Ollama is the offline path / quota fallback.",
                    )

                    gr.HTML('<div class="sr-side-divider"></div>')

                    with gr.Column(elem_classes=["sr-side-section-grow"]):
                        gr.Markdown('<p class="sr-rail-title">Last turn</p>')
                        with gr.Accordion("Retrieved evidence", open=False):
                            chunks_md = gr.Markdown(
                                value="_Send a question to see top-5 chunks._"
                            )
                        with gr.Accordion("Latency breakdown", open=False):
                            latency_md = gr.Markdown(
                                value="_Stage timings appear after each answer._"
                            )

        # --- Corpus browse (flush under the workspace; no spacer gap) ---
        with gr.Column(elem_classes=["sr-gallery-wrap"]):
            gr.Markdown(
                """
<p class="sr-section-label">Browse the corpus</p>
<p class="sr-section-help">Click a page to open a full preview. Use <b>Close preview</b> to return to the thumbnails (also fills a starter question).</p>
"""
            )
            if pipeline.gallery_items:
                # Custom lightbox: Gradio Gallery's built-in X often fails to exit preview.
                # allow_preview=False → click selects; we show our own full image + Close.
                gallery_strip = gr.Column(visible=True)
                with gallery_strip:
                    gallery = gr.Gallery(
                        value=pipeline.gallery_items,
                        label="Sample pages from indexed PDFs",
                        columns=5,
                        rows=1,
                        height=220,
                        interactive=False,
                        show_label=False,
                        allow_preview=False,
                        object_fit="contain",
                        buttons=[],
                        elem_classes=["sr-gallery"],
                    )
                    gallery.sources = []

                preview_panel = gr.Column(visible=False, elem_classes=["sr-preview-panel"])
                with preview_panel:
                    close_preview_btn = gr.Button(
                        "Close preview",
                        elem_classes=["sr-ghost"],
                    )
                    preview_image = gr.Image(
                        value=None,
                        label="Page preview",
                        show_label=False,
                        interactive=False,
                        height=640,
                        buttons=["fullscreen"],
                    )

                gallery.select(
                    fn=pipeline.open_corpus_preview,
                    outputs=[msg, gallery_strip, preview_panel, preview_image],
                )
                close_preview_btn.click(
                    fn=pipeline.close_corpus_preview,
                    outputs=[gallery_strip, preview_panel, preview_image],
                )
            else:
                gr.Markdown("_No page previews available._")

        # --- Wiring (same behavior as legacy UI) ---
        # No @spaces.GPU: embed/rerank stay on CPU so ZeroGPU daily quota is not consumed.
        def _send(message, history, sid, backend_val):
            hist, sid_out, chunks, latency, status, backend_upd = pipeline.chat(
                message, history, sid, backend_val
            )
            return hist, sid_out, sid_out, "", chunks, latency, status, backend_upd

        send_outputs = [
            chatbot,
            session_id,
            session_box,
            msg,
            chunks_md,
            latency_md,
            status_md,
            backend,
        ]
        send_btn.click(
            fn=_send,
            inputs=[msg, chatbot, session_id, backend],
            outputs=send_outputs,
        )
        msg.submit(
            fn=_send,
            inputs=[msg, chatbot, session_id, backend],
            outputs=send_outputs,
        )

        def _new():
            sid, hist, chunks, latency, status = pipeline.new_session()
            return hist, sid, sid, "", chunks, latency, status

        new_btn.click(
            fn=_new,
            outputs=[chatbot, session_id, session_box, msg, chunks_md, latency_md, status_md],
        )

        def _resume(rid):
            sid, hist, chunks, latency, status = pipeline.resume_session(rid)
            return hist, sid, sid, chunks, latency, status

        resume_btn.click(
            fn=_resume,
            inputs=[resume_in],
            outputs=[chatbot, session_id, session_box, chunks_md, latency_md, status_md],
        )

        def _on_load():
            sid, hist, chunks, latency, status = pipeline.new_session()
            return hist, sid, sid, "", chunks, latency, status

        demo.load(
            fn=_on_load,
            outputs=[chatbot, session_id, session_box, msg, chunks_md, latency_md, status_md],
            # Ensure the blue header is visible on first paint (not mid-page).
            js="() => { requestAnimationFrame(() => window.scrollTo({ top: 0, left: 0, behavior: 'instant' })); }",
        )
    return demo


def main() -> None:
    pipeline = Pipeline()
    demo = build_ui(pipeline)
    demo.queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        css=APP_CSS,
        theme=_build_theme(),
        favicon_path=None,
        js="""
        () => {
          const jumpTop = () => window.scrollTo({ top: 0, left: 0, behavior: 'instant' });
          jumpTop();
          setTimeout(jumpTop, 50);
          setTimeout(jumpTop, 250);
        }
        """,
    )


if __name__ == "__main__":
    main()
