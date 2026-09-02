"""NL-to-SQL model adapters: Ollama plus hosted APIs."""

from __future__ import annotations

import logging
import re
from typing import Callable, Dict, Optional

import requests
import sqlglot

from atomsql.cache import get_cached_sql, put_cached_sql
from atomsql.config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL,
    DEFAULT_OLLAMA_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    MODEL_CLAUDE,
    MODEL_DEEPSEEK,
    MODEL_GEMINI,
    MODEL_GPT,
    MODEL_LLAMA,
    MODEL_QWEN,
    OLLAMA_URL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_DEEPSEEK_MODEL,
    OPENROUTER_LLAMA_MODEL,
)

log = logging.getLogger("atomsql.models")


def _raise_for_status(response: requests.Response) -> None:
    if response.ok:
        return
    detail = (response.text or "").strip()
    if len(detail) > 400:
        detail = detail[:400] + "..."
    raise RuntimeError(f"HTTP {response.status_code}: {detail or response.reason}")


def _sql_parses(sql: str, dialect: str = "sqlite") -> bool:
    if not sql:
        return False
    try:
        sqlglot.parse_one(sql, read=dialect)
        return True
    except Exception:
        return False


def _salvage_sql(text: str) -> str:
    """Recover SQL from models that emit Python-style concatenated strings."""
    t = re.sub(r'"\s*\n\s*"', " ", text or "")
    t = t.replace('"', "")
    match = re.search(r"(?is)\b((?:with|select)\b.+)", t)
    if not match:
        return ""
    cand = match.group(1).strip().rstrip(";")
    while cand.endswith(")") and cand.count("(") < cand.count(")"):
        cand = cand[:-1].rstrip()
    return cand if _sql_parses(cand) else ""


def extract_sql(text: str) -> str:
    """Best-effort cleanup when a model wraps SQL in markdown or prose."""
    raw = (text or "").strip()
    if not raw:
        return raw
    fence = re.search(r"```(?:sql)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    match = re.search(r"(?is)\b((?:with|select)\b.+?)(?:;?\s*$)", raw)
    candidate = match.group(1).strip().rstrip(";") if match else raw.split("\n\n")[0].strip().rstrip(";")
    if _sql_parses(candidate):
        return candidate
    return _salvage_sql(raw) or candidate


def build_sql_prompt(question: str, schema_str: str) -> str:
    return (
        "You are a text-to-SQL model for SQLite.\n"
        "Use ONLY table and column names that appear in the schema.\n"
        "Do NOT invent names.\n"
        "Return ONLY one SQL query. No explanation.\n"
        "Try to satisfy constraints if possible.\n\n"
        f"Question: {question}\n"
        f"Schema: {schema_str}\n"
        "SQL:"
    )


def build_ollama_prompt(question: str, schema_str: str) -> str:
    return build_sql_prompt(question, schema_str)


def call_ollama(prompt: str, model_name: str = DEFAULT_OLLAMA_MODEL) -> str:
    payload = {"model": model_name, "prompt": prompt, "stream": False}
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    _raise_for_status(response)
    return response.json()["response"]


def _require(name: str, value: str) -> str:
    if not value:
        raise RuntimeError(f"{name} is not set")
    return value


def call_openai_compatible(
    prompt: str,
    *,
    api_key: str,
    model: str,
    base_url: str,
    key_name: str,
    extra_headers: Optional[Dict[str, str]] = None,
    temperature: Optional[float] = 0,
) -> str:
    _require(key_name, api_key)
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    payload: Dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if temperature is not None:
        payload["temperature"] = temperature
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120,
    )
    _raise_for_status(response)
    return response.json()["choices"][0]["message"]["content"]


def call_openai(prompt: str) -> str:
    return call_openai_compatible(
        prompt,
        api_key=OPENAI_API_KEY,
        model=OPENAI_MODEL,
        base_url=OPENAI_BASE_URL,
        key_name="OPENAI_API_KEY",
        temperature=None,
    )


def call_anthropic(prompt: str) -> str:
    _require("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)
    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": ANTHROPIC_MODEL,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=120,
    )
    _raise_for_status(response)
    parts = response.json().get("content") or []
    return "".join(part.get("text", "") for part in parts if part.get("type") == "text")


def call_gemini(prompt: str) -> str:
    _require("GEMINI_API_KEY", GEMINI_API_KEY)
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    response = requests.post(
        url,
        params={"key": GEMINI_API_KEY},
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0},
        },
        timeout=120,
    )
    _raise_for_status(response)
    candidates = response.json().get("candidates") or []
    parts = (((candidates[0] or {}).get("content") or {}).get("parts") or []) if candidates else []
    return "".join(part.get("text", "") for part in parts)


def call_deepseek(prompt: str) -> str:
    if DEEPSEEK_API_KEY:
        return call_openai_compatible(
            prompt,
            api_key=DEEPSEEK_API_KEY,
            model=DEEPSEEK_MODEL,
            base_url="https://api.deepseek.com",
            key_name="DEEPSEEK_API_KEY",
        )
    return call_openrouter(prompt, OPENROUTER_DEEPSEEK_MODEL)


def call_openrouter(prompt: str, model: str) -> str:
    return call_openai_compatible(
        prompt,
        api_key=OPENROUTER_API_KEY,
        model=model,
        base_url=OPENROUTER_BASE_URL,
        key_name="OPENROUTER_API_KEY",
        extra_headers={
            "HTTP-Referer": "http://127.0.0.1:8501",
            "X-Title": "AtomSQL",
        },
    )


def _run_chat(label: str, caller: Callable[[str], str], prompt: str) -> str:
    log.info("Calling %s", label)
    return extract_sql(caller(prompt))


def _backend_model_for(model_id: str) -> str:
    backends = {
        MODEL_QWEN: f"ollama:{DEFAULT_OLLAMA_MODEL}",
        MODEL_GPT: f"openai:{OPENAI_MODEL}",
        MODEL_CLAUDE: f"anthropic:{ANTHROPIC_MODEL}",
        MODEL_GEMINI: f"gemini:{GEMINI_MODEL}",
        MODEL_LLAMA: f"openrouter:{OPENROUTER_LLAMA_MODEL}",
        MODEL_DEEPSEEK: (
            f"deepseek:{DEEPSEEK_MODEL}"
            if DEEPSEEK_API_KEY
            else f"openrouter:{OPENROUTER_DEEPSEEK_MODEL}"
        ),
    }
    if model_id not in backends:
        raise ValueError(f"Unknown model: {model_id}")
    return backends[model_id]


def generate_sql_for_model(model_id: str, question: str, schema_str: str) -> str:
    backend_model = _backend_model_for(model_id)
    cached = get_cached_sql(question, schema_str, model_id, backend_model)
    if cached is not None:
        return cached

    prompt = build_sql_prompt(question, schema_str)
    generators: Dict[str, Callable[[], str]] = {
        MODEL_QWEN: lambda: extract_sql(call_ollama(prompt, model_name=DEFAULT_OLLAMA_MODEL)),
        MODEL_GPT: lambda: _run_chat(MODEL_GPT, call_openai, prompt),
        MODEL_CLAUDE: lambda: _run_chat(MODEL_CLAUDE, call_anthropic, prompt),
        MODEL_GEMINI: lambda: _run_chat(MODEL_GEMINI, call_gemini, prompt),
        MODEL_LLAMA: lambda: _run_chat(
            MODEL_LLAMA, lambda p: call_openrouter(p, OPENROUTER_LLAMA_MODEL), prompt
        ),
        MODEL_DEEPSEEK: lambda: _run_chat(MODEL_DEEPSEEK, call_deepseek, prompt),
    }
    if model_id not in generators:
        raise ValueError(f"Unknown model: {model_id}")
    sql = generators[model_id]()
    put_cached_sql(question, schema_str, model_id, backend_model, sql)
    return sql
