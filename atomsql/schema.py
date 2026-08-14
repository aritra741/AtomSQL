"""Spider-style schema formatting for prompts and alignment."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple


def singularize_token(token: str) -> str:
    if token.endswith("ies") and len(token) > 3:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def spider_type_to_sqlite(col_type: str) -> str:
    t = (col_type or "").lower()
    if t in {"number", "int", "integer"}:
        return "INTEGER"
    if t in {"float", "real", "double"}:
        return "REAL"
    if t in {"bool", "boolean"}:
        return "INTEGER"
    return "TEXT"


def format_schema_model_style(schema: Dict[str, Any]) -> str:
    """Compact schema string used by T5 / Ollama prompts."""
    table_names = schema["table_names_original"]
    col_names = schema["column_names_original"]
    col_types = schema.get("column_types", None)
    primary_keys = schema.get("primary_keys", [])
    foreign_keys = schema.get("foreign_keys", [])

    pk_set = set(primary_keys)
    table_cols = {i: [] for i in range(len(table_names))}
    for i, (tidx, col) in enumerate(col_names):
        if tidx == -1:
            continue
        ctype = col_types[i] if col_types else "text"
        table_cols[tidx].append((i, col, ctype))

    fk_map = {a: b for a, b in foreign_keys}

    chunks = []
    for tidx, tname in enumerate(table_names):
        parts = [f'"{tname}"']
        for col_idx, col, ctype in table_cols[tidx]:
            parts.append(f'"{col}" {ctype} ,')

        fk_parts = []
        for col_idx, col, _ in table_cols[tidx]:
            if col_idx in fk_map:
                ref_idx = fk_map[col_idx]
                ref_tidx, ref_col = col_names[ref_idx]
                if ref_tidx != -1:
                    fk_parts.append(
                        f'"{col}" {col_types[col_idx] if col_types else "text"} from '
                        f'"{table_names[ref_tidx]}" "{ref_col}"'
                    )
        parts.append("foreign_key: " + (" , ".join(fk_parts) + " ," if fk_parts else ""))

        pk_cols = [f'"{col}"' for (col_idx, col, _) in table_cols[tidx] if col_idx in pk_set]
        parts.append("primary key: " + (" ".join(pk_cols) if pk_cols else ""))
        chunks.append(" ".join(parts))

    return " [SEP] ".join(chunks)


def schema_to_struct_typed(
    schema: Dict[str, Any],
) -> Tuple[Dict[str, List[Tuple[str, str]]], List[Tuple[str, str]]]:
    """table -> [(col, type)] plus foreign keys as (from, to) pairs."""
    table_names = schema["table_names_original"]
    col_names = schema["column_names_original"]
    col_types = schema.get("column_types", [])
    foreign = schema.get("foreign_keys", [])

    schema_tables: Dict[str, List[Tuple[str, str]]] = {name: [] for name in table_names}
    for col_idx, (tidx, col) in enumerate(col_names):
        if tidx == -1:
            continue
        ctype = col_types[col_idx] if col_types and col_idx < len(col_types) else "text"
        schema_tables[table_names[tidx]].append((col, ctype))

    foreign_keys: List[Tuple[str, str]] = []
    for a, b in foreign:
        a_tidx, a_col = col_names[a]
        b_tidx, b_col = col_names[b]
        if a_tidx == -1 or b_tidx == -1:
            continue
        foreign_keys.append((f"{table_names[a_tidx]}.{a_col}", f"{table_names[b_tidx]}.{b_col}"))

    return schema_tables, foreign_keys


def struct_to_ddl_typed(schema_tables: Dict[str, list], foreign_keys: list) -> str:
    ddl_lines = []
    for table, cols in schema_tables.items():
        col_defs = ",\n".join([f'  "{c}" {spider_type_to_sqlite(t)}' for (c, t) in cols])
        ddl_lines.append(f'CREATE TABLE "{table}" (\n{col_defs}\n);')

    if foreign_keys:
        ddl_lines.append("-- Foreign Keys:")
        for a, b in foreign_keys:
            ddl_lines.append(f"-- {a} -> {b}")

    return "\n\n".join(ddl_lines)


def build_schema_concept_map(schema_json: Dict[str, Any]) -> Dict[str, Set[str]]:
    """Map NL-ish tokens (students -> student) onto schema identifiers."""
    concept_map: Dict[str, Set[str]] = defaultdict(set)
    for table_name in schema_json.get("table_names_original", []):
        low = table_name.lower()
        concept_map[low].add(low)
        concept_map[singularize_token(low)].add(low)

    for _, col_name in schema_json.get("column_names_original", []):
        if col_name == "*":
            continue
        low = col_name.lower()
        concept_map[low].add(low)
        concept_map[singularize_token(low)].add(low)
    return concept_map
