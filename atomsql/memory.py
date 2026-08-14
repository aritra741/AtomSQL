"""Persistent user-preference memory (panel H)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List

from atomsql.config import MEMORY_STORE_PATH, MODEL_LABELS, MODEL_PREF_DEFAULTS


@dataclass
class MemoryRow:
    nl_atom: str
    sql_scores: Dict[str, float]


@dataclass
class MemoryStore:
    rows: List[MemoryRow]
    model_pref: Dict[str, float]


def canonical_model_name(model_name: str) -> str:
    return MODEL_LABELS.get(model_name, model_name)


def load_memory_store(path: str = MEMORY_STORE_PATH) -> MemoryStore:
    if not os.path.exists(path):
        return MemoryStore(rows=[], model_pref=MODEL_PREF_DEFAULTS.copy())

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows = [MemoryRow(**r) for r in raw.get("rows", [])]
    model_pref = MODEL_PREF_DEFAULTS.copy()
    for key, value in raw.get("model_pref", {}).items():
        model_pref[canonical_model_name(key)] = value
    return MemoryStore(rows=rows, model_pref=model_pref)


def save_memory_store(store: MemoryStore, path: str = MEMORY_STORE_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows": [asdict(r) for r in store.rows],
                "model_pref": store.model_pref,
            },
            f,
            indent=2,
        )


def update_H_with_click(store: MemoryStore, nl_atom: str, sql_atom: str, boost: float = 0.35) -> None:
    for row in store.rows:
        if row.nl_atom == nl_atom:
            row.sql_scores[sql_atom] = row.sql_scores.get(sql_atom, 0.0) + boost
            total = sum(row.sql_scores.values())
            if total > 0:
                row.sql_scores = {k: v / total for k, v in row.sql_scores.items()}
            return
    store.rows.append(MemoryRow(nl_atom=nl_atom, sql_scores={sql_atom: 1.0}))


def update_model_pref(store: MemoryStore, model_name: str, delta: float = 0.05) -> None:
    model_name = canonical_model_name(model_name)
    store.model_pref[model_name] = store.model_pref.get(model_name, 0.0) + delta
