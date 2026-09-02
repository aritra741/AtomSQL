"""Shared constants for the AtomSQL demo."""

from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

DEBUG = os.environ.get("ATOMSQL_DEBUG", "").lower() in {"1", "true", "yes"}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b-instruct")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-pro-preview")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_LLAMA_MODEL = os.environ.get("OPENROUTER_LLAMA_MODEL", "meta-llama/llama-4-maverick")
OPENROUTER_DEEPSEEK_MODEL = os.environ.get("OPENROUTER_DEEPSEEK_MODEL", "deepseek/deepseek-v4-flash")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

BETA = 2.0
LAMBDA_MODEL_PREF = 0.15
TOPK_MEMORY = 5
MEMORY_STORE_PATH = os.environ.get("ATOMSQL_MEMORY", "memory_store.json")
API_CACHE_PATH = os.environ.get("ATOMSQL_API_CACHE", "api_cache.json")
API_CACHE_ENABLED = os.environ.get("ATOMSQL_CACHE", "1").lower() not in {"0", "false", "no", "off"}

# Fine-grained atoms used for cross-model Jaccard / support scoring.
BUCKETS = ["select", "from", "join_edges", "where", "group_by", "having", "order_by", "limit"]

# Clause-level atoms shown in the UI: (SELECT ...), (FROM ...), ...
CLAUSE_ORDER = ["select", "from", "join", "where", "group_by", "having", "order_by", "limit"]

MODEL_QWEN = "Qwen 2.5"
MODEL_GPT = "GPT-5"
MODEL_CLAUDE = "Claude Sonnet 5"
MODEL_GEMINI = "Gemini 3.1 Pro"
MODEL_LLAMA = "Llama 4 Maverick"
MODEL_DEEPSEEK = "DeepSeek V4"

MODEL_LABELS = {
    "Ollama": MODEL_QWEN,
    "Llama 3.1": MODEL_QWEN,
    "Qwen 2.5": MODEL_QWEN,
    "GPT-4o": MODEL_GPT,
    "GPT-5": MODEL_GPT,
    "Claude 3.5 Sonnet": MODEL_CLAUDE,
    "Claude Sonnet 5": MODEL_CLAUDE,
    "Gemini 1.5 Pro": MODEL_GEMINI,
    "Gemini 3.1 Pro": MODEL_GEMINI,
    "Llama 3.1 70B": MODEL_LLAMA,
    "Llama 4 Maverick": MODEL_LLAMA,
    "DeepSeek-Coder": MODEL_DEEPSEEK,
    "DeepSeek V4": MODEL_DEEPSEEK,
}

MODEL_PREF_DEFAULTS = {
    MODEL_QWEN: 0.0,
    MODEL_GPT: 0.0,
    MODEL_CLAUDE: 0.0,
    MODEL_GEMINI: 0.0,
    MODEL_LLAMA: 0.0,
    MODEL_DEEPSEEK: 0.0,
}

AVAILABLE_MODELS = [
    {"id": MODEL_GPT, "label": MODEL_GPT, "group": "selected", "active": True},
    {"id": MODEL_CLAUDE, "label": MODEL_CLAUDE, "group": "selected", "active": True},
    {"id": MODEL_QWEN, "label": MODEL_QWEN, "group": "selected", "active": True},
    {"id": MODEL_GEMINI, "label": MODEL_GEMINI, "group": "commercial", "active": False},
    {"id": MODEL_LLAMA, "label": MODEL_LLAMA, "group": "open_source", "active": False},
    {"id": MODEL_DEEPSEEK, "label": MODEL_DEEPSEEK, "group": "open_source", "active": False},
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
