"""Minimal Ollama HTTP client (local, free), with optional streaming TTFT."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "mistral"


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def ollama_chat(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    system: str | None = None,
    temperature: float = 0.1,
    timeout_s: float = 180.0,
) -> str:
    result = ollama_chat_timed(
        prompt,
        model=model,
        host=host,
        system=system,
        temperature=temperature,
        timeout_s=timeout_s,
        stream=False,
    )
    return result["content"]


def ollama_chat_timed(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    system: str | None = None,
    temperature: float = 0.1,
    timeout_s: float = 300.0,
    stream: bool = True,
) -> dict[str, Any]:
    """
    Returns:
      content, ttft_s (None if non-stream), llm_total_s, streamed
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": _messages(prompt, system),
        "stream": stream,
        "options": {"temperature": temperature},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_s: float | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if not stream:
                body = json.loads(resp.read().decode("utf-8"))
                content = str((body.get("message") or {}).get("content") or "").strip()
                total = time.perf_counter() - t0
                if not content:
                    raise RuntimeError(f"Unexpected Ollama response: {body!r}")
                return {
                    "content": content,
                    "ttft_s": None,
                    "llm_total_s": round(total, 4),
                    "streamed": False,
                }

            parts: list[str] = []
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") or {}
                piece = msg.get("content") or ""
                if piece:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    parts.append(piece)
                if chunk.get("done"):
                    break
            content = "".join(parts).strip()
            total = time.perf_counter() - t0
            if not content:
                raise RuntimeError("Empty streamed Ollama response")
            return {
                "content": content,
                "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
                "llm_total_s": round(total, 4),
                "streamed": True,
            }
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Ollama request failed ({host}). Is `ollama serve` running? {e}"
        ) from e
