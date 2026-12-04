"""
OpenAI-compatible chat client (Groq, Hugging Face Inference, etc.).

Uses the official `openai` SDK against a configurable base_url.
API key resolved from GROQ_API_KEY or OPENAI_API_KEY (never hard-coded).
"""
from __future__ import annotations

import os
import time
from typing import Any


DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.groq.com/openai/v1"
# Groq retired llama-3.1-8b-instant for free/developer tiers (2026-08-16).
# Replacement recommended by Groq: openai/gpt-oss-20b (fast, OpenAI-compatible).
DEFAULT_OPENAI_COMPAT_MODEL = "openai/gpt-oss-20b"


def resolve_openai_compat_api_key(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    for env_name in ("GROQ_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()
    raise RuntimeError(
        "No API key found. Set GROQ_API_KEY or OPENAI_API_KEY "
        "(or pass openai_api_key) for the OpenAI-compatible provider."
    )


def resolve_openai_compat_base_url(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip().rstrip("/")
    return (
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("GROQ_BASE_URL")
        or DEFAULT_OPENAI_COMPAT_BASE_URL
    ).rstrip("/")


def resolve_openai_compat_model(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    return (
        os.environ.get("GROQ_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or DEFAULT_OPENAI_COMPAT_MODEL
    )


def is_cloud_rate_limit_error(exc: BaseException) -> bool:
    """True for Groq/OpenAI-compatible daily/minute quota exhaustion (HTTP 429)."""
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    name = type(exc).__name__.lower()
    if "ratelimit" in name or "rate_limit" in name:
        return True
    msg = str(exc).lower()
    needles = (
        "rate limit",
        "rate_limit",
        "ratelimit",
        "too many requests",
        "quota",
        "tokens per day",
        "requests per day",
        "tpd",
        "rpd",
    )
    return any(n in msg for n in needles)


def openai_compatible_chat_timed(
    prompt: str,
    *,
    model: str | None = None,
    system: str | None = None,
    temperature: float = 0.1,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float = 120.0,
    stream: bool = True,
) -> dict[str, Any]:
    """
    Returns:
      content, ttft_s, llm_total_s, streamed, provider
    """
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError(
            "The `openai` package is required for cloud LLM backends. "
            "Install with: pip install openai"
        ) from e

    model = resolve_openai_compat_model(model)
    client = OpenAI(
        api_key=resolve_openai_compat_api_key(api_key),
        base_url=resolve_openai_compat_base_url(base_url),
        timeout=timeout_s,
    )
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    t0 = time.perf_counter()
    ttft_s: float | None = None

    if not stream:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            stream=False,
        )
        content = (resp.choices[0].message.content or "").strip()
        total = time.perf_counter() - t0
        if not content:
            raise RuntimeError(f"Empty OpenAI-compatible response: {resp!r}")
        return {
            "content": content,
            "ttft_s": None,
            "llm_total_s": round(total, 4),
            "streamed": False,
            "provider": "openai_compatible",
        }

    parts: list[str] = []
    stream_resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    for chunk in stream_resp:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        piece = getattr(delta, "content", None) or ""
        if piece:
            if ttft_s is None:
                ttft_s = time.perf_counter() - t0
            parts.append(piece)

    content = "".join(parts).strip()
    total = time.perf_counter() - t0
    if not content:
        raise RuntimeError("Empty streamed OpenAI-compatible response")
    return {
        "content": content,
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "llm_total_s": round(total, 4),
        "streamed": True,
        "provider": "openai_compatible",
    }
