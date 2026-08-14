"""Shared constants for the AtomSQL demo."""

from __future__ import annotations

import os

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEBUG = os.environ.get("ATOMSQL_DEBUG", "").lower() in {"1", "true", "yes"}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b-instruct")
DEFAULT_T5 = os.environ.get("T5_MODEL", "gaussalgo/T5-LM-Large-text2sql-spider")
DEFAULT_SQLCODER = os.environ.get("SQLCODER_MODEL", "defog/sqlcoder-7b-2")

BETA = 2.0
LAMBDA_MODEL_PREF = 0.15
TOPK_MEMORY = 5
MEMORY_STORE_PATH = os.environ.get("ATOMSQL_MEMORY", "memory_store.json")

# Fine-grained atoms used for cross-model Jaccard / support scoring.
BUCKETS = ["select", "from", "join_edges", "where", "group_by", "having", "order_by", "limit"]

# Clause-level atoms shown in the UI: (SELECT ...), (FROM ...), ...
CLAUSE_ORDER = ["select", "from", "join", "where", "group_by", "having", "order_by", "limit"]

MODEL_LABELS = {
    "Ollama": "Llama 3.1",
    "Llama 3.1": "Llama 3.1",
    "T5SQL": "T5SQL",
    "SQLCoder": "SQLCoder",
}

MODEL_PREF_DEFAULTS = {
    "Llama 3.1": 0.0,
    "T5SQL": 0.0,
    "SQLCoder": 0.0,
}

AVAILABLE_MODELS = [
    {"id": "SQLCoder", "label": "SQLCoder", "group": "selected", "active": True},
    {"id": "T5SQL", "label": "T5SQL", "group": "selected", "active": True},
    {"id": "Llama 3.1", "label": "Llama 3.1", "group": "selected", "active": True},
    {"id": "GPT-4o", "label": "GPT-4o", "group": "commercial", "active": False},
    {"id": "Claude 3.5 Sonnet", "label": "Claude 3.5 Sonnet", "group": "commercial", "active": False},
    {"id": "Gemini 1.5 Pro", "label": "Gemini 1.5 Pro", "group": "commercial", "active": False},
    {"id": "Llama 3.1 70B", "label": "Llama 3.1 70B", "group": "open_source", "active": False},
    {"id": "DeepSeek-Coder", "label": "DeepSeek-Coder", "group": "open_source", "active": False},
]

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
