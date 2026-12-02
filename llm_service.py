"""
Server-side LLM client for Mugen: Nightfall Archive.
Uses Python's standard library so zero external packages are required.
Supports:
- Google Gemini (GEMINI_API_KEY)
- Groq (GROQ_API_KEY)
- OpenAI-compatible APIs (OPENAI_API_KEY)
API keys remain strictly on the server and are never sent to the browser.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_GEMINI_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash")
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
REQUEST_TIMEOUT_SECONDS = 25


def _redact_secrets(text: str) -> str:
    """Strip any API keys or bearer tokens before logging or returning error strings."""
    cleaned = re.sub(r"([?&]key=)[^&\s\"']+", r"\1[REDACTED]", text)
    cleaned = re.sub(r"(Bearer\s+)[A-Za-z0-9._-]+", r"\1[REDACTED]", cleaned)
    return cleaned


def get_llm_status() -> Dict[str, Any]:
    """Return non-secret configuration status for the active LLM provider."""
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return {
            "configured": True,
            "provider": "gemini",
            "model": os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODELS[0]).strip()
            or DEFAULT_GEMINI_MODELS[0],
        }
    if os.environ.get("GROQ_API_KEY", "").strip():
        return {
            "configured": True,
            "provider": "groq",
            "model": os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
            or DEFAULT_GROQ_MODEL,
        }
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return {
            "configured": True,
            "provider": "openai_compatible",
            "model": os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()
            or DEFAULT_OPENAI_MODEL,
        }
    return {
        "configured": False,
        "provider": None,
        "model": None,
    }


def _call_gemini_single(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    history: Sequence[Dict[str, str]],
    temperature: float,
) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )

    contents: List[Dict[str, Any]] = []
    for item in history[-10:]:
        role = "model" if item.get("role") == "assistant" else "user"
        content = str(item.get("content", "")).strip()
        if content:
            contents.append({"role": role, "parts": [{"text": content[:2000]}]})
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 1500,
        },
    }

    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return None, _redact_secrets(f"Gemini API HTTP {exc.code}: {body[:220]}"), exc.code
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return None, _redact_secrets(f"Gemini API request failed: {exc}"), None

    candidates = data.get("candidates") or []
    for candidate in candidates:
        parts = (candidate.get("content") or {}).get("parts") or []
        texts = [str(p.get("text", "")) for p in parts if p.get("text")]
        joined = "\n".join(texts).strip()
        if joined:
            return joined, None, 200

    return None, "Gemini API returned an empty response.", 200


def _call_gemini(
    api_key: str,
    configured_model: Optional[str],
    system_prompt: str,
    user_prompt: str,
    history: Sequence[Dict[str, str]],
    temperature: float,
) -> Tuple[Optional[str], Optional[str]]:
    models = (
        [configured_model]
        if configured_model
        else list(DEFAULT_GEMINI_MODELS)
    )
    last_err: Optional[str] = None
    for model in models:
        text, err, status = _call_gemini_single(
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=history,
            temperature=temperature,
        )
        if text:
            return text, None
        last_err = err
        # Only fall back on 404/400 model-not-found when using default list
        if status not in {400, 404}:
            break
    return None, last_err


def _call_openai_compatible(
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    history: Sequence[Dict[str, str]],
    temperature: float,
) -> Tuple[Optional[str], Optional[str]]:
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for item in history[-10:]:
        role = "assistant" if item.get("role") == "assistant" else "user"
        content = str(item.get("content", "")).strip()
        if content:
            messages.append({"role": role, "content": content[:2000]})
    messages.append({"role": "user", "content": user_prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 1500,
    }

    req = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    try:
        with urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return None, _redact_secrets(f"LLM API HTTP {exc.code}: {body[:220]}")
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return None, _redact_secrets(f"LLM API request failed: {exc}")

    choices = data.get("choices") or []
    if choices:
        content = ((choices[0].get("message") or {}).get("content") or "").strip()
        if content:
            return content, None

    return None, "LLM API returned an empty response."


def generate_reply(
    system_prompt: str,
    user_prompt: str,
    history: Optional[Sequence[Dict[str, str]]] = None,
    temperature: float = 0.4,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Generate a conversational response using the configured server-side LLM.
    Returns (reply_text, error_message).
    """
    safe_history = list(history or [])
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        configured_model = os.environ.get("GEMINI_MODEL", "").strip() or None
        return _call_gemini(
            api_key=gemini_key,
            configured_model=configured_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=safe_history,
            temperature=temperature,
        )

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        return _call_openai_compatible(
            api_key=groq_key,
            base_url=DEFAULT_GROQ_BASE_URL,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=safe_history,
            temperature=temperature,
        )

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        base_url = (
            os.environ.get("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip()
            or DEFAULT_OPENAI_BASE_URL
        )
        model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
        return _call_openai_compatible(
            api_key=openai_key,
            base_url=base_url,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            history=safe_history,
            temperature=temperature,
        )

    return None, "No server-side LLM API key is configured."
