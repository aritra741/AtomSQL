"""Cross-model atom agreement and best/alternative atom construction."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from atomsql.config import BUCKETS, CLAUSE_ORDER, LAMBDA_MODEL_PREF
from atomsql.sql import parse_sql_into_buckets, stable_id

log = logging.getLogger("atomsql.agreement")


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def color_tier(support: int) -> str:
    if support >= 3:
        return "high"
    if support == 2:
        return "med"
    return "low"


def normalize_model_prefs(model_pref: Dict[str, float], models: List[str]) -> Dict[str, float]:
    prior = 1.0
    values = [prior + max(0.0, model_pref.get(m, 0.0)) for m in models]
    total = sum(values)
    if total <= 1e-12:
        even = 1.0 / max(len(models), 1)
        return {m: even for m in models}
    return {m: (prior + max(0.0, model_pref.get(m, 0.0))) / total for m in models}


@dataclass
class AgreementResult:
    canon_sql: Dict[str, str]
    buckets_by_model: Dict[str, Dict[str, Set[str]]]
    clause_atoms_by_model: Dict[str, Dict[str, List[str]]]
    atom_support: Dict[Tuple[str, str], Dict[str, Any]]
    clause_atom_support: Dict[Tuple[str, str], Dict[str, Any]]
    model_bucket_sim: Dict[str, Dict[str, float]]
    model_total: Dict[str, float]


def compute_bucket_agreement(
    sqls: Dict[str, str],
    dialect: str = "sqlite",
    bucket_weights: Optional[Dict[str, float]] = None,
    support_points: Optional[Dict[int, float]] = None,
) -> AgreementResult:
    """Score models by shared atoms plus per-bucket Jaccard similarity."""
    if support_points is None:
        support_points = {2: 1.0, 3: 2.0}
    if bucket_weights is None:
        bucket_weights = {
            "select": 0.3,
            "from": 0.4,
            "join_edges": 1.0,
            "where": 0.7,
            "group_by": 0.5,
            "having": 0.8,
            "order_by": 0.4,
            "limit": 0.4,
        }

    canon_sql: Dict[str, str] = {}
    buckets_by_model: Dict[str, Dict[str, Set[str]]] = {}
    clause_atoms_by_model: Dict[str, Dict[str, List[str]]] = {}
    failed_models: List[str] = []

    for model, sql in sqls.items():
        try:
            csql, buckets, clause_atoms = parse_sql_into_buckets(sql, dialect=dialect)
        except Exception as exc:
            log.warning("Skipping unparseable SQL from %s: %s", model, exc)
            failed_models.append(model)
            continue
        canon_sql[model] = csql
        buckets_by_model[model] = buckets
        clause_atoms_by_model[model] = clause_atoms

    if not buckets_by_model:
        raise RuntimeError(
            "No model produced parseable SQL. "
            + "; ".join(f"{m} failed to parse" for m in failed_models)
        )

    models = [m for m in sqls.keys() if m in buckets_by_model]

    support: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for model in models:
        for bucket in BUCKETS:
            for atom in buckets_by_model[model][bucket]:
                support[(bucket, atom)].append(model)
    atom_support = {k: {"support": len(ms), "models": sorted(ms)} for k, ms in support.items()}

    clause_support: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for model in models:
        for bucket in CLAUSE_ORDER:
            for atom in clause_atoms_by_model[model].get(bucket, []):
                clause_support[(bucket, atom)].append(model)
    clause_atom_support = {k: {"support": len(ms), "models": sorted(ms)} for k, ms in clause_support.items()}

    model_total = {m: 0.0 for m in models}
    for (bucket, _atom), info in atom_support.items():
        k = info["support"]
        if k < 2:
            continue
        pts = float(support_points.get(k, 0.0)) * float(bucket_weights.get(bucket, 1.0))
        for model in info["models"]:
            model_total[model] += pts

    model_bucket_sim: Dict[str, Dict[str, float]] = {m: {} for m in models}
    for model in models:
        for bucket in BUCKETS:
            sims = [
                jaccard(buckets_by_model[model][bucket], buckets_by_model[other][bucket])
                for other in models
                if other != model
            ]
            avg_sim = sum(sims) / max(len(sims), 1)
            model_bucket_sim[model][bucket] = avg_sim
            model_total[model] += 0.5 * float(bucket_weights.get(bucket, 1.0)) * avg_sim

    return AgreementResult(
        canon_sql=canon_sql,
        buckets_by_model=buckets_by_model,
        clause_atoms_by_model=clause_atoms_by_model,
        atom_support=atom_support,
        clause_atom_support=clause_atom_support,
        model_bucket_sim=model_bucket_sim,
        model_total=model_total,
    )


def build_best_clause_atoms(
    best_model: str,
    clause_atoms_by_model: Dict[str, Dict[str, List[str]]],
    atom_support: Dict[Tuple[str, str], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    models = list(clause_atoms_by_model.keys())
    others = [m for m in models if m != best_model]
    items: List[Dict[str, Any]] = []

    for bucket in CLAUSE_ORDER:
        for atom_text in clause_atoms_by_model[best_model].get(bucket, []):
            info = atom_support.get((bucket, atom_text), {"support": 1, "models": [best_model]})
            k = int(info.get("support", 1))
            alts = []
            seen_alts = set()
            for other in others:
                for alt_text in clause_atoms_by_model[other].get(bucket, []):
                    if alt_text == atom_text or alt_text in seen_alts:
                        continue
                    seen_alts.add(alt_text)
                    alt_info = atom_support.get((bucket, alt_text), {"support": 1, "models": [other]})
                    alt_k = int(alt_info.get("support", 1))
                    alts.append({
                        "model": other,
                        "bucket": bucket,
                        "text": alt_text,
                        "support": alt_k,
                        "colorTier": color_tier(alt_k),
                    })
            alts.sort(key=lambda x: (-x["support"], x["model"], x["text"]))
            items.append({
                "id": stable_id(bucket, atom_text),
                "bucket": bucket,
                "text": atom_text,
                "support": k,
                "colorTier": color_tier(k),
                "supportModels": info.get("models", []),
                "alternatives": alts,
                "isExtra": False,
            })
    return items


def build_extra_clause_atoms(
    best_model: str,
    clause_atoms_by_model: Dict[str, Dict[str, List[str]]],
    atom_support: Dict[Tuple[str, str], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    models = list(clause_atoms_by_model.keys())
    others = [m for m in models if m != best_model]
    extras = []

    for bucket in CLAUSE_ORDER:
        best_set = set(clause_atoms_by_model[best_model].get(bucket, []))
        if best_set:
            continue
        other_set: Set[str] = set()
        for other in others:
            other_set |= set(clause_atoms_by_model[other].get(bucket, []))

        for atom_text in sorted(other_set - best_set):
            info = atom_support.get((bucket, atom_text), {"support": 1, "models": []})
            k = int(info.get("support", 1))
            alts = []
            for other in others:
                if atom_text in clause_atoms_by_model[other].get(bucket, []):
                    alts.append({
                        "model": other,
                        "bucket": bucket,
                        "text": atom_text,
                        "support": k,
                        "colorTier": color_tier(k),
                    })
            extras.append({
                "id": stable_id(bucket, atom_text),
                "bucket": bucket,
                "text": atom_text,
                "support": k,
                "colorTier": color_tier(k),
                "supportModels": info.get("models", []),
                "alternatives": alts,
                "isExtra": True,
            })
    return extras


def aggregate_model_atom_score(
    model_name: str,
    clause_atoms_by_model: Dict[str, Dict[str, List[str]]],
    sql_atoms: List[str],
    P: List[List[float]],
) -> float:
    model_atoms = set()
    for bucket in CLAUSE_ORDER:
        for atom in clause_atoms_by_model[model_name].get(bucket, []):
            model_atoms.add(atom)

    idxs = [j for j, atom in enumerate(sql_atoms) if atom in model_atoms]
    if not idxs:
        return 0.0
    total = 0.0
    for j in idxs:
        total += sum(P[i][j] for i in range(len(P)))
    return total / len(idxs)


def compute_final_model_scores(
    models: List[str],
    clause_atoms_by_model: Dict[str, Dict[str, List[str]]],
    sql_atoms: List[str],
    P: List[List[float]],
    model_pref: Dict[str, float],
    lambda_model_pref: float = LAMBDA_MODEL_PREF,
) -> Dict[str, Dict[str, float]]:
    out = {}
    normalized_pref = normalize_model_prefs(model_pref, models)
    for model in models:
        s_atom = aggregate_model_atom_score(model, clause_atoms_by_model, sql_atoms, P)
        pref = normalized_pref.get(model, 0.0)
        out[model] = {
            "S_atom": s_atom,
            "Pref": pref,
            "S_final": s_atom * (1.0 + lambda_model_pref * pref),
        }
    return out
