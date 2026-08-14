"""End-to-end AtomSQL run: generate, align, score, and assemble the UI payload."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import torch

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
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_SQLCODER,
    DEFAULT_T5,
    DEVICE,
    LAMBDA_MODEL_PREF,
)
from atomsql.memory import load_memory_store
from atomsql.models import (
    build_ollama_prompt,
    call_ollama,
    call_sqlcoder,
    extract_sql,
    load_sqlcoder,
    load_t5,
    t5_prompt,
)
from atomsql.schema import format_schema_model_style, schema_to_struct_typed, struct_to_ddl_typed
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


def generate_three_sqls(
    question: str,
    schema_json: Dict[str, Any],
    enable_ollama: bool = True,
    enable_t5: bool = True,
    enable_sqlcoder: bool = True,
    beta: float = BETA,
    lambda_model_pref: float = LAMBDA_MODEL_PREF,
) -> Dict[str, Any]:
    schema_str = format_schema_model_style(schema_json)
    schema_tables, foreign_keys = schema_to_struct_typed(schema_json)
    schema_ddl = struct_to_ddl_typed(schema_tables, foreign_keys)

    selected_models = []
    if enable_sqlcoder:
        selected_models.append("SQLCoder")
    if enable_t5:
        selected_models.append("T5SQL")
    if enable_ollama:
        selected_models.append("Llama 3.1")
    if not selected_models:
        raise ValueError("At least one model must be active.")

    sqls: Dict[str, str] = {}
    errors: Dict[str, str] = {}

    if enable_ollama:
        try:
            ollama_prompt = build_ollama_prompt(question, schema_str)
            log.info("Using Ollama model: %s", DEFAULT_OLLAMA_MODEL)
            sqls["Llama 3.1"] = extract_sql(call_ollama(ollama_prompt, model_name=DEFAULT_OLLAMA_MODEL))
            log.debug("Ollama SQL: %s", sqls["Llama 3.1"])
        except Exception as exc:
            errors["Llama 3.1"] = str(exc)
            log.warning("Ollama failed: %s", exc)

    if enable_t5:
        t5 = load_t5(DEFAULT_T5)
        if t5 is not None:
            try:
                t5_tok, t5_model = t5
                prompt = t5_prompt(question, schema_str)
                inputs = t5_tok(prompt, return_tensors="pt", truncation=True).to(DEVICE)
                with torch.inference_mode():
                    out = t5_model.generate(**inputs, max_new_tokens=128, num_beams=1, do_sample=False)
                sqls["T5SQL"] = extract_sql(t5_tok.decode(out[0], skip_special_tokens=True))
                log.debug("T5 SQL: %s", sqls["T5SQL"])
            except Exception as exc:
                errors["T5SQL"] = str(exc)
                log.warning("T5 failed: %s", exc)
        else:
            errors["T5SQL"] = "model failed to load"

    if enable_sqlcoder:
        sqlcoder = load_sqlcoder(DEFAULT_SQLCODER)
        if sqlcoder is not None:
            try:
                sqlcoder_tok, sqlcoder_model = sqlcoder
                sqls["SQLCoder"] = extract_sql(call_sqlcoder(question, schema_ddl, sqlcoder_tok, sqlcoder_model))
                log.debug("SQLCoder SQL: %s", sqls["SQLCoder"])
            except Exception as exc:
                errors["SQLCoder"] = str(exc)
                log.warning("SQLCoder failed: %s", exc)
        else:
            errors["SQLCoder"] = "model unavailable (CUDA/bitsandbytes required)"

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
        "model_pref_normalized": normalize_model_prefs(store.model_pref, list(sqls.keys())),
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
    }
