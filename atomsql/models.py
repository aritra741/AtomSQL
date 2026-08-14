"""NL-to-SQL model adapters: Ollama, T5SQL, and SQLCoder."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional, Set, Tuple

import requests
import sqlglot
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig

from atomsql.config import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_SQLCODER,
    DEFAULT_T5,
    DEVICE,
    OLLAMA_URL,
)

log = logging.getLogger("atomsql.models")

_T5_CACHE: Dict[str, Tuple[Any, Any]] = {}
_SQLCODER_CACHE: Dict[str, Tuple[Any, Any]] = {}
_T5_FAILED: Set[str] = set()
_SQLCODER_FAILED: Set[str] = set()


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


def call_ollama(prompt: str, model_name: str = DEFAULT_OLLAMA_MODEL) -> str:
    payload = {"model": model_name, "prompt": prompt, "stream": False}
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["response"]


def build_ollama_prompt(question: str, schema_str: str) -> str:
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


def t5_prompt(question: str, schema_str: str) -> str:
    return f"Question: {question}\nSchema: {schema_str}\n"


def call_sqlcoder(question: str, schema_ddl: str, tokenizer, model, max_new_tokens: int = 128) -> str:
    prompt = f"""### Task
Generate a SQL query to answer [QUESTION]{question}[/QUESTION]

### Database Schema
The query will run on a database with the following schema:
{schema_ddl}
### Answer
Given the database schema, here is the SQL query that [QUESTION]{question}[/QUESTION]
[SQL]
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    sql = text.split("[SQL]", 1)[1].strip() if "[SQL]" in text else text.strip()
    return sql.split("\n\n")[0].strip()


def load_t5(t5_name: str = DEFAULT_T5) -> Optional[Tuple[Any, Any]]:
    if t5_name in _T5_CACHE:
        return _T5_CACHE[t5_name]
    if t5_name in _T5_FAILED:
        return None
    try:
        log.info("Loading T5: %s on %s", t5_name, DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(t5_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            t5_name,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        ).to(DEVICE)
        model.eval()
        _T5_CACHE[t5_name] = (tokenizer, model)
        log.info("T5 ready")
        return _T5_CACHE[t5_name]
    except Exception as exc:
        _T5_FAILED.add(t5_name)
        log.warning("T5 unavailable (%s)", exc)
        return None


def load_sqlcoder(sqlcoder_id: str = DEFAULT_SQLCODER) -> Optional[Tuple[Any, Any]]:
    if sqlcoder_id in _SQLCODER_CACHE:
        return _SQLCODER_CACHE[sqlcoder_id]
    if sqlcoder_id in _SQLCODER_FAILED:
        return None
    if DEVICE != "cuda":
        log.info("SQLCoder skipped (requires CUDA + bitsandbytes)")
        _SQLCODER_FAILED.add(sqlcoder_id)
        return None
    try:
        log.info("Loading SQLCoder: %s", sqlcoder_id)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        tokenizer = AutoTokenizer.from_pretrained(sqlcoder_id, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            sqlcoder_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.float16,
        )
        model.eval()
        _SQLCODER_CACHE[sqlcoder_id] = (tokenizer, model)
        log.info("SQLCoder ready")
        return _SQLCODER_CACHE[sqlcoder_id]
    except Exception as exc:
        _SQLCODER_FAILED.add(sqlcoder_id)
        log.warning("SQLCoder unavailable (%s)", exc)
        return None
