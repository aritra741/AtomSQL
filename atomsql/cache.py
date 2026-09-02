"""Persistent cache for per-model NL→SQL API responses."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from atomsql.config import API_CACHE_ENABLED, API_CACHE_PATH

log = logging.getLogger("atomsql.cache")

_LOCK = threading.Lock()
_CACHE: Optional[Dict[str, Any]] = None


def _path() -> Path:
    return Path(API_CACHE_PATH)


def _load() -> Dict[str, Any]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    path = _path()
    if path.is_file():
        try:
            _CACHE = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(_CACHE, dict):
                _CACHE = {"entries": {}}
        except Exception as exc:
            log.warning("Failed to read API cache (%s); starting empty", exc)
            _CACHE = {"entries": {}}
    else:
        _CACHE = {"entries": {}}
    _CACHE.setdefault("entries", {})
    return _CACHE


def _save() -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_CACHE, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def cache_key(question: str, schema_str: str, model_id: str, backend_model: str) -> str:
    payload = {
        "question": " ".join((question or "").split()),
        "schema": (schema_str or "").strip(),
        "model_id": model_id,
        "backend_model": backend_model,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return digest


def get_cached_sql(question: str, schema_str: str, model_id: str, backend_model: str) -> Optional[str]:
    if not API_CACHE_ENABLED:
        return None
    key = cache_key(question, schema_str, model_id, backend_model)
    with _LOCK:
        entry = _load()["entries"].get(key)
    if not entry:
        return None
    sql = entry.get("sql")
    if not sql:
        return None
    log.info("Cache hit %s (%s)", model_id, backend_model)
    return sql


def put_cached_sql(
    question: str,
    schema_str: str,
    model_id: str,
    backend_model: str,
    sql: str,
) -> None:
    if not API_CACHE_ENABLED or not sql:
        return
    key = cache_key(question, schema_str, model_id, backend_model)
    with _LOCK:
        store = _load()
        store["entries"][key] = {
            "question": " ".join((question or "").split()),
            "model_id": model_id,
            "backend_model": backend_model,
            "sql": sql,
        }
        _save()
    log.info("Cache store %s (%s)", model_id, backend_model)
