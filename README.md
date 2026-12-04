---
title: Shareholder RAG
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: "6.32.0"
app_file: app.py
pinned: false
license: mit
---

# Multimodal RAG for Shareholder Letter PDFs

**Live demo:** [dhanyashanbhag00/shareholder-rag](https://huggingface.co/spaces/dhanyashanbhag00/shareholder-rag) · direct app: [dhanyashanbhag00-shareholder-rag.hf.space](https://dhanyashanbhag00-shareholder-rag.hf.space)  
**Source code:** [github.com/Dhanya-Shanbhag/multimodal-conversational-rag](https://github.com/Dhanya-Shanbhag/multimodal-conversational-rag)

> **UI note:** The Gradio demo is designed for **desktop / laptop** browsers. Mobile works for basic asking, but layout and corpus browsing are not optimized for phones.

A **conversational multimodal RAG** system over shareholder PDFs that mix narrative text with figures and financial metrics tables (native text + chart OCR).

Built as a **data science portfolio project** to demonstrate end-to-end RAG engineering: multimodal ingest, retrieve→rerank→grounding/refusal, multi-turn query rewriting with Postgres sessions, dual local/cloud LLMs, evaluation, and a Gradio demo.

---

## Problem

Shareholder letters and earnings PDFs are not plain text. Important numbers often sit in:

- native extractable text,
- **vector-drawn charts and tables** (no useful embedded image),
- or raster figures that need OCR.

A text-only pipeline under-indexes those pages. Calling a vision-language model on every user question is also too slow for a practical local demo.

**Goal:** build a modular multimodal RAG stack that does heavy vision work **once at ingest**, then answers with citations from a small, high-quality context window—and prove it with metrics, not anecdotes.

---

## Solution overview

```text
PDFs
  → extract text + images; render chart-heavy pages
  → PaddleOCR on renders
  → chunk with metadata (pdf / page / type / figure_id)
  → embed (BGE-small) → Chroma
  → query: retrieve 30 → cross-encoder rerank → top 5
  → evidence gate → LLM (Ollama default | optional cloud API) + citations
  → evaluate: Hit@k / MRR / refusal / latency / faithfulness
```

**Design choices :**

| Choice | Rationale |
|--------|-----------|
| OCR + page render at ingest | Keeps query path fast; charts become searchable text |
| Separate retrieve vs rerank | Diagnose ranking failures without blindly raising `k` |
| Final context = top 5 | Controls LLM noise and citation quality |
| Grounding threshold on rerank score | Cheap refusal for out-of-scope questions |
| Frozen eval set + tagged run artifacts | Results are reproducible and comparable across LLMs |
| Local-only stack | Ollama, PaddleOCR, sentence-transformers, Chroma |

---

## Tech stack

| Component | Tool |
|-----------|------|
| PDF parsing / render | PyMuPDF |
| OCR | PaddleOCR (PP-OCRv5; pinned stack for Windows stability) |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Vector store | Chroma (persistent, local) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generator | Ollama (`mistral` default); optional OpenAI-compatible cloud (e.g. Groq) |
| Faithfulness judge | Local LLM-as-judge (Ollama) |
| Demo UI | Gradio (`app.py`) |
| Language | Python 3.11 |

Local workflow stays free (Ollama + open models). Cloud API mode is optional for sub-2s demo latency.

---

## Corpus

Two public-style shareholder PDFs under `data/`:

| Document | Pages |
|----------|-------|
| Capgemini Letter to Shareholders (July 2026) | 6 |
| Duolingo Q1 FY2026 Shareholder Letter | 25 |

**Ingest outcomes on this corpus:** 31 pages processed; 10 pages triggered render+OCR (drawing-heavy heuristic); **147** indexed chunks (**115** native text, **32** OCR).

The ingest path is document-agnostic: additional shareholder-style PDFs can be dropped into `data/` and processed with the same scripts.

---

## Repository structure

```text
multimodal_rag/
├── data/                 # Input PDFs
├── configs/v1.yaml       # Model names, k values, thresholds
├── src/
│   ├── ingest/           # Page artifacts, OCR trigger, chunking
│   ├── index/            # Embeddings + Chroma write/load
│   ├── retrieve/         # Candidate retrieval + rerank
│   └── generate/         # Grounding, Ollama answers, faithfulness
├── scripts/              # CLI entrypoints (ingest → ask → eval)
├── eval/                 # Questions, qrels, metrics helpers
├── app.py                # Gradio UI (local + Hugging Face Spaces)
├── artifacts/            # Ingest/runs gitignored; chroma/v1 trackable for deploy
├── requirements.txt
└── README.md
```

---

## Setup

**Requirements:** Python 3.11, [Ollama](https://ollama.com), and a pulled generator model (`ollama pull mistral`).

```bat
cd multimodal_rag
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

For local OCR / re-ingest only (not needed for the demo app):

```bat
pip install -r requirements-local.txt
```

Use the venv for all commands:

```bat
.\.venv\Scripts\python.exe scripts\<script>.py
```

On Windows OCR runs, these env vars are recommended (also used during development):

```powershell
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True"
$env:FLAGS_use_mkldnn="0"
```

---

## Running the pipeline

### Ingest → chunk → index

```powershell
.\.venv\Scripts\python.exe scripts\ingest_all_pages.py
.\.venv\Scripts\python.exe scripts\build_chunks.py
.\.venv\Scripts\python.exe scripts\build_chroma_index.py
```

Index lands in `artifacts/chroma/v1/`. For fair evaluation, rebuild into a new directory if indexing inputs change rather than silently overwriting mid-experiment.

### Ask (CLI)

```powershell
.\.venv\Scripts\python.exe scripts\ask.py "What were Duolingo DAUs in Q1 2026?"
```

Optional: `--ollama-model phi3:mini`, or `--llm-provider openai_compatible` with `GROQ_API_KEY` / `OPENAI_API_KEY` set.

### Conversational UI (Gradio, multi-turn)

Requires PostgreSQL via `DATABASE_URL` (local Windows Postgres or hosted free tier for Spaces).

```powershell
# Create DB once in Postgres, then:
$env:DATABASE_URL = "postgresql://USER:PASSWORD@localhost:5432/multimodal_rag"
.\.venv\Scripts\python.exe scripts\init_conversation_db.py
.\.venv\Scripts\python.exe app.py
```

Features: chat thread, **anonymous session UUID** (copy to resume after refresh/restart), optional Resume ID, corpus page gallery (desktop full preview + Close), Cloud vs Ollama, grounding refusals, top-5 chunks + latency. Follow-ups are **rewritten** before retrieval; history is never treated as a fact source. Message retention (default 24h UTC) is cleaned **opportunistically** (advisory lock — works on HF Spaces without cron). Groq quota → clear message + Local Ollama fallback when available. **Best viewed on desktop.**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### Deploy (e.g. Hugging Face Spaces)

Live Space: [dhanyashanbhag00/shareholder-rag](https://huggingface.co/spaces/dhanyashanbhag00/shareholder-rag)

Serve from the **pre-built** index—do not re-run OCR on the server:

1. Ensure `artifacts/chroma/v1/` exists locally (from ingest → chunk → index).
2. Upload / commit it with the app (other ingest artifacts stay ignored).
3. Gradio Space with `app_file=app.py` (this account uses **ZeroGPU** hardware).
4. Set Space secrets: `GROQ_API_KEY` (or `OPENAI_API_KEY`), and **`DATABASE_URL`** for hosted Postgres (Neon/Supabase/etc., SSL as required).
5. Optional Space variable: `GRADIO_SSR_MODE=false` (avoids Node SSR issues).
6. Embed/rerank run on **CPU** in the Space so ZeroGPU daily quota is not burned per question; answers use Groq.
7. Cloud backend uses `configs/v1.yaml` (default Groq + `openai/gpt-oss-20b`). Override with `GROQ_MODEL` if needed.

CLI `scripts/ask.py` stays **single-turn** and does not need Postgres. Spaces typically use Cloud API only (Ollama fallback needs a local Ollama host).

### Evaluate

```powershell
# Retrieval + grounding metrics
.\.venv\Scripts\python.exe scripts\run_eval.py

# Generation sample (latency + faithfulness); tag the run for comparison
.\.venv\Scripts\python.exe scripts\run_eval.py --with-generation --generation-limit 5 --ollama-model mistral --judge-model mistral --run-tag mistral_pilot

# Compare two generation runs
.\.venv\Scripts\python.exe scripts\compare_llm_runs.py --baseline artifacts\runs\<a>.json --candidate artifacts\runs\<b>.json
```

Diagnostic probes (no generator): `scripts/probe_retrieve.py`, `scripts/probe_rerank.py`.

Config defaults live in `configs/v1.yaml`.

---

## Evaluation

### Protocol

| Asset | Content |
|-------|---------|
| `eval/questions.jsonl` | **33** questions: **25** in-scope, **8** out-of-domain (OOD) |
| `eval/qrels.json` | Page-level relevance for in-scope items (`pdf` + `page`) |
| Metrics | Hit@k, Recall@k, MRR@k (page-level); refusal accuracy; stage latency; faithfulness |

Retrieval metrics do **not** depend on the answer LLM. Generation/latency/faithfulness do—and were compared with a **fixed judge model** (`mistral`) when swapping generators.

Full generation+faithfulness over all 25 in-scope questions is expensive on CPU Ollama (~minutes per question). Reported generation numbers use a **5-question pilot** plus targeted retests; retrieval and grounding use the full 33-question set.

### Retrieval (25 in-scope)

| Metric | Dense retrieve | After rerank | Final top-5 |
|--------|----------------|--------------|-------------|
| Hit@1 | 0.52 | **0.76** | **0.76** |
| Hit@5 | 0.88 | **0.92** | **0.92** |
| MRR@5 | 0.67 | **0.83** | **0.83** |

Reranking recovers a large share of ranking errors without expanding the final context window—consistent with treating retrieve and rerank as separate failure modes.

### Grounding / refusal

| Split | Result |
|-------|--------|
| In-scope (score gate) | **25/25** allowed through (no premature refuse) |
| OOD (score gate) | **7/8** refused (**87.5%**); one lexical-overlap leak (e.g. “revenue” for another company) often still caught by the LLM layer |

### Latency (mistral pilot, same hardware class as development)

Approximate mean stage times on a laptop CPU (~16 GB RAM):

| Stage | Mean time |
|-------|-----------|
| Vector search | ~0.06 s |
| Rerank | ~3 s |
| LLM (total) | ~120 s |
| End-to-end ask | ~165 s |

**Insight:** rerank is cheap relative to generation; optimizing the local LLM (or hardware) dominates UX latency.

### Generator comparison (5-question pilot; judge fixed)

| Model | Answered | Faithfulness (answered) | Mean total latency |
|-------|----------|-------------------------|---------------------|
| `mistral` | 2/5 | **1.0** | ~165 s |
| `qwen2.5:1.5b` | 0/5 | — | ~25 s (~6.6× faster) |
| `phi3:mini` | 4/5 | **0.25** | ~159 s |

**Default choice:** `mistral`—best faithfulness among options tested. Smaller models trade quality or answer rate for speed; comparison JSONs are kept under `artifacts/runs/` for transparency.

### Generation robustness

Early pilots showed **false refusals**: the model returned “insufficient evidence” even when the correct metric was in the top-5 context (confirmed by evidence audit + strong rerank scores).

Prompt and retry policy updates recovered **5/5 answers** on the pilot set (`q001`–`q005`). A remaining issue is occasional **adjacent-metric substitution** (e.g. reporting Net Income when asked for Total Bookings)—faithfulness can still look high because the wrong number appears in the same evidence block. That is an answer-relevance / table-disambiguation problem, not a retrieval miss.

---

## Engineering lessons (resume talking points)

1. **Multimodal gap is often structural, not “missing OCR.”** Several metrics pages had many vector drawings and zero embedded images—page rendering was required.
2. **Pin the OCR stack.** Newer PaddleOCR builds failed on this Windows environment; a pinned PP-OCRv5 configuration made ingest reproducible.
3. **Separate vector quality from rerank quality.** Raising `k` was not the first lever; rerank lifted Hit@1 substantially.
4. **Measure generators with the same judge and tagged artifacts.** Latency wins (Qwen) are easy to over-index if refusal/faithfulness collapse.
5. **False refuse ≠ empty retrieval.** Audit context before changing the index.

---

## Limitations

- No image-caption VLM path yet (decorative photos add little; charts rely on OCR + native text).
- Some table-specific pages remain harder to retrieve than highlights pages.
- Local LLM latency dominates interactive use on CPU (mitigated in demos via optional cloud OpenAI-compatible backend).
- Faithfulness is an automated local judge, not human annotation.
- Most of `artifacts/` stays gitignored; commit `artifacts/chroma/v1/` when deploying a Space. Share eval JSONs deliberately if publishing results.
- Automated unit tests are not yet a focus of this repository.

---

## Possible extensions

- Ingest-time captions for non-text figures  
- Stronger table structure extraction  
- Answer-relevance scoring or metric-label consistency checks  
- Larger local generators when GPU/memory allows  
- Hybrid lexical + dense retrieval for exact financial line items  

---

## Skills demonstrated

Multimodal document ingest · OCR pipelines · chunking & metadata design · dense retrieval · cross-encoder reranking · grounded generation · refusal behavior · offline evaluation design · latency instrumentation · local LLM experimentation · reproducible experiment logging

---

## Disclaimer

Built for portfolio and learning under a **local / open-source / unpaid** constraint. PDFs in `data/` are third-party materials—use them consistently with applicable terms and laws.
