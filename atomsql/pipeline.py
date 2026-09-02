"""End-to-end AtomSQL run: generate, align, score, and assemble the UI payload."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from atomsql.agreement import (
    build_best_clause_atoms,
    build_extra_clause_atoms,
    compute_bucket_agreement,
    compute_final_model_scores,
    normalize_model_prefs,
)
from atomsql.alignment import (
    build_M_raw_and_M,
    build_U,
    build_confidence_matrix,
    build_ui_alignment_payload,
    collect_candidate_sql_atoms,
    compute_P,
    extract_nl_atoms,
)
from atomsql.config import (
    AVAILABLE_MODELS,
    BETA,
    BUCKETS,
    DEBUG,
    LAMBDA_MODEL_PREF,
    MODEL_CLAUDE,
    MODEL_GEMINI,
    MODEL_GPT,
    MODEL_QWEN,
)
from atomsql.memory import load_memory_store
from atomsql.models import generate_sql_for_model
from atomsql.schema import format_schema_model_style
from atomsql.sql import build_sql_tree

log = logging.getLogger("atomsql.pipeline")


def _print_matrix(name: str, row_labels: List[str], col_labels: List[str], matrix: Any) -> None:
    print(f"\n{name}:")
    if not row_labels or not col_labels:
        print("  (empty)")
        return
    print("  " + " | ".join(f"{c[:16]:>16}" for c in col_labels))
    for i, row in enumerate(row_labels):
        vals = []
        for j in range(len(col_labels)):
            value = matrix[i][j] if i < len(matrix) and j < len(matrix[i]) else 0.0
            vals.append(f"{float(value):16.3f}")
        print(f"  {row[:24]:<24} | {' | '.join(vals)}")


def _resolve_selected_models(
    enabled_models: Optional[List[str]],
    enable_ollama: bool,
    enable_openai: bool,
    enable_anthropic: bool,
    enable_gemini: bool,
) -> List[str]:
    if enabled_models:
        return list(dict.fromkeys(enabled_models))
    selected = []
    if enable_openai:
        selected.append(MODEL_GPT)
    if enable_anthropic:
        selected.append(MODEL_CLAUDE)
    if enable_ollama:
        selected.append(MODEL_QWEN)
    if enable_gemini:
        selected.append(MODEL_GEMINI)
    return selected


def generate_three_sqls(
    question: str,
    schema_json: Dict[str, Any],
    enable_ollama: bool = True,
    enable_openai: bool = True,
    enable_anthropic: bool = True,
    enable_gemini: bool = False,
    enabled_models: Optional[List[str]] = None,
    beta: float = BETA,
    lambda_model_pref: float = LAMBDA_MODEL_PREF,
    enable_t5: bool = False,
    enable_sqlcoder: bool = False,
) -> Dict[str, Any]:
    del enable_t5, enable_sqlcoder
    schema_str = format_schema_model_style(schema_json)

    selected_models = _resolve_selected_models(
        enabled_models,
        enable_ollama,
        enable_openai,
        enable_anthropic,
        enable_gemini,
    )
    if not selected_models:
        raise ValueError("At least one model must be active.")

    sqls: Dict[str, str] = {}
    errors: Dict[str, str] = {}

    for model_id in selected_models:
        try:
            sqls[model_id] = generate_sql_for_model(model_id, question, schema_str)
            log.debug("%s SQL: %s", model_id, sqls[model_id])
        except Exception as exc:
            errors[model_id] = str(exc)
            log.warning("%s failed: %s", model_id, exc)

    if not sqls:
        raise RuntimeError("No model produced SQL. " + "; ".join(f"{k}: {v}" for k, v in errors.items()))

    agree = compute_bucket_agreement(sqls, dialect="sqlite")
    sqls = {m: s for m, s in sqls.items() if m in agree.canon_sql}
    store = load_memory_store()

    nl_atoms = extract_nl_atoms(question)
    sql_atom_vocab = collect_candidate_sql_atoms(agree.clause_atoms_by_model)
    M_raw, M, candidate_map = build_M_raw_and_M(
        nl_atoms=nl_atoms,
        sql_atoms=sql_atom_vocab,
        clause_atom_support=agree.clause_atom_support,
        schema_json=schema_json,
    )
    U = build_U(nl_atoms=nl_atoms, sql_atoms=sql_atom_vocab, M=M, store=store)
    P = compute_P(M, U, beta=beta)
    C = build_confidence_matrix(M_raw, P)
    model_scores = compute_final_model_scores(
        models=list(sqls.keys()),
        clause_atoms_by_model=agree.clause_atoms_by_model,
        sql_atoms=sql_atom_vocab,
        P=P,
        model_pref=store.model_pref,
        lambda_model_pref=lambda_model_pref,
    )

    if DEBUG:
        print("\n================ MATRIX DEBUG ================")
        print("Question:", question)
        print("\nNL atoms:")
        for i, x in enumerate(nl_atoms):
            print(f"  {i}: {x}")
        print("\nSQL atom vocab:")
        for j, a in enumerate(sql_atom_vocab):
            print(f"  {j}: {a}")
        _print_matrix("M_raw", nl_atoms, sql_atom_vocab, M_raw)
        _print_matrix("M", nl_atoms, sql_atom_vocab, M)
        _print_matrix("U", nl_atoms, sql_atom_vocab, U)
        _print_matrix("P", nl_atoms, sql_atom_vocab, P)
        _print_matrix("C", nl_atoms, sql_atom_vocab, C)
        print("\nModel scores:")
        for model_name, vals in model_scores.items():
            print(
                f"  {model_name}: "
                f"S_atom={vals['S_atom']:.4f}, "
                f"Pref={vals['Pref']:.4f}, "
                f"S_final={vals['S_final']:.4f}"
            )
        print("==============================================\n")

    best_model = max(model_scores.keys(), key=lambda m: model_scores[m]["S_final"])
    best_sql = sqls[best_model]
    best_atoms = build_best_clause_atoms(
        best_model=best_model,
        clause_atoms_by_model=agree.clause_atoms_by_model,
        atom_support=agree.clause_atom_support,
    )
    extra_atoms = build_extra_clause_atoms(
        best_model=best_model,
        clause_atoms_by_model=agree.clause_atoms_by_model,
        atom_support=agree.clause_atom_support,
    )
    ui_alignment = build_ui_alignment_payload(
        nl_atoms=nl_atoms,
        sql_atoms=sql_atom_vocab,
        C=C,
        topk_links=3,
        preferred_sql_atoms=[atom["text"] for atom in best_atoms],
        schema_json=schema_json,
    )

    return {
        "sqls": sqls,
        "selected_models": selected_models,
        "available_models": AVAILABLE_MODELS,
        "best_model": best_model,
        "best_sql": best_sql,
        "best_canon_sql": agree.canon_sql[best_model],
        "nl_atoms": nl_atoms,
        "sql_atom_vocab": sql_atom_vocab,
        "candidate_map": candidate_map,
        "M": M,
        "U": U,
        "P": P,
        "beta": beta,
        "lambda_model_pref": lambda_model_pref,
        "model_scores": model_scores,
        "model_pref": store.model_pref,
        # Panel H shows preference over selected models, not only those that
        # returned SQL this run. Scoring still normalizes over successful models.
        "model_pref_normalized": normalize_model_prefs(store.model_pref, selected_models),
        "model_total": agree.model_total,
        "model_bucket_sim": agree.model_bucket_sim,
        "canon_sql": agree.canon_sql,
        "buckets_by_model": {
            m: {b: sorted(list(agree.buckets_by_model[m][b])) for b in BUCKETS}
            for m in sqls.keys()
        },
        "best_atoms": best_atoms,
        "extra_atoms": extra_atoms,
        "sql_tree": build_sql_tree(best_sql, highlighted_atoms={atom["text"] for atom in best_atoms}),
        "M_raw": M_raw,
        "C": C,
        "nl_items": ui_alignment["nl_items"],
        "sql_items": ui_alignment["sql_items"],
        "errors": errors,
    }
