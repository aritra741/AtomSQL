import streamlit as st
import requests
import json
from typing import Dict, Any, List, Tuple
import sqlglot
from sqlglot import exp

# Optional heavy deps (only used if you enable those models)
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM, BitsAndBytesConfig

# -----------------------------
# Config
# -----------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "llama3"

T5_MODEL_NAME = "gaussalgo/T5-LM-Large-text2sql-spider"
SQLCODER_ID = "defog/sqlcoder-7b-2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Ollama
# -----------------------------
def call_ollama(prompt: str, model: str) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["response"]

def build_sql_only_prompt(question: str, schema: str) -> str:
    return (
        "You are a text-to-SQL model for SQLite.\n"
        "Use ONLY table and column names that appear in the schema.\n"
        "Do NOT invent names.\n"
        "Return ONLY one SQL query. No explanation.\n\n"
        f"Question: {question}\n"
        f"Schema:\n{schema}\n"
        "SQL:"
    )

# -----------------------------
# SQLCoder
# -----------------------------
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
    sql = sql.split("\n\n")[0].strip()
    return sql

# -----------------------------
# T5LM
# -----------------------------
def t5_prompt(question: str, schema: str) -> str:
    return f"Question: {question}\nSchema: {schema}\n"

# -----------------------------
# Atom extraction
# -----------------------------
def split_and(expr):
    if isinstance(expr, exp.And):
        return split_and(expr.left) + split_and(expr.right)
    return [expr]

def extract_atoms(sql: str) -> Dict[str, Any]:
    """
    Returns atoms in JSON-friendly types (lists/bools/str/None).
    """
    ast = sqlglot.parse_one(sql, read="sqlite")

    atoms = {
        "tables": set(),
        "columns": set(),
        "aggregations": set(),
        "distinct": False,
        "predicates": set(),
        "joins": set(),
        "group_by": set(),
        "order_by": set(),
        "limit": None,
    }

    for t in ast.find_all(exp.Table):
        if t.name:
            atoms["tables"].add(t.name.lower())

    for c in ast.find_all(exp.Column):
        if c.table:
            atoms["columns"].add(f"{c.table.lower()}.{c.name.lower()}")
        else:
            atoms["columns"].add(c.name.lower())

    for f in ast.find_all(exp.Func):
        if f.name:
            name = f.name.upper()
            if name in {"COUNT", "SUM", "AVG", "MIN", "MAX"}:
                atoms["aggregations"].add(name)

    atoms["distinct"] = any(True for _ in ast.find_all(exp.Distinct))

    where = ast.args.get("where")
    if where:
        for cond in split_and(where.this):
            atoms["predicates"].add(cond.sql(dialect="sqlite"))

    having = ast.args.get("having")
    if having:
        for cond in split_and(having.this):
            atoms["predicates"].add(cond.sql(dialect="sqlite"))

    for j in ast.find_all(exp.Join):
        on_expr = j.args.get("on")
        if on_expr:
            atoms["joins"].add(on_expr.sql(dialect="sqlite"))

    group = ast.args.get("group")
    if group:
        for g in group.expressions:
            atoms["group_by"].add(g.sql(dialect="sqlite"))

    order = ast.args.get("order")
    if order:
        for o in order.expressions:
            atoms["order_by"].add(o.sql(dialect="sqlite"))

    limit = ast.args.get("limit")
    if limit and limit.this:
        atoms["limit"] = limit.this.sql(dialect="sqlite")

    # JSON-friendly
    return {
        "tables": sorted(atoms["tables"]),
        "columns": sorted(atoms["columns"]),
        "aggregations": sorted(atoms["aggregations"]),
        "distinct": bool(atoms["distinct"]),
        "predicates": sorted(atoms["predicates"]),
        "joins": sorted(atoms["joins"]),
        "group_by": sorted(atoms["group_by"]),
        "order_by": sorted(atoms["order_by"]),
        "limit": atoms["limit"],
    }

# -----------------------------
# Cross-model atom agreement scoring
# -----------------------------
ATOM_WEIGHTS = {
    "tables": 2.0,
    "columns": 2.0,
    "predicates": 2.0,
    "joins": 1.5,
    "aggregations": 1.0,
    "group_by": 1.0,
    "order_by": 0.5,
    "distinct": 0.5,
    "limit": 0.5,
}

def jaccard(a: List[str], b: List[str]) -> float:
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

def atom_similarity(a_atoms: Dict[str, Any], b_atoms: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    """
    Weighted similarity across atom types.
    Returns (overall, per_type dict).
    """
    per = {}
    total_w = 0.0
    total = 0.0

    for k, w in ATOM_WEIGHTS.items():
        total_w += w

        if k in {"tables","columns","predicates","joins","aggregations","group_by","order_by"}:
            s = jaccard(a_atoms.get(k, []), b_atoms.get(k, []))
        elif k == "distinct":
            s = 1.0 if bool(a_atoms.get("distinct")) == bool(b_atoms.get("distinct")) else 0.0
        elif k == "limit":
            s = 1.0 if (a_atoms.get("limit") == b_atoms.get("limit")) else 0.0
        else:
            s = 0.0

        per[k] = s
        total += w * s

    return (total / total_w if total_w > 0 else 0.0), per

def format_schema_model_style(schema):
    table_names = schema["table_names_original"]              # list[str]
    col_names = schema["column_names_original"]               # list[[table_idx, col]]
    col_types = schema.get("column_types", None)              # list[str]
    primary_keys = schema.get("primary_keys", [])             # list[int] (col idx)
    foreign_keys = schema.get("foreign_keys", [])             # list[[col_idx_a, col_idx_b]]

    # Build helper maps
    pk_set = set(primary_keys)

    # For each table, collect its columns with types
    table_cols = {i: [] for i in range(len(table_names))}
    for i, (tidx, col) in enumerate(col_names):
        if tidx == -1:
            continue
        ctype = col_types[i] if col_types else "text"
        table_cols[tidx].append((i, col, ctype))

    # Foreign key map: col_idx -> referenced col_idx
    fk_map = {}
    for a, b in foreign_keys:
        fk_map[a] = b

    chunks = []
    for tidx, tname in enumerate(table_names):
        parts = []
        # Table name first (quoted like example)
        parts.append(f"\"{tname}\"")

        # Then columns: "Col" type , ...
        for (col_idx, col, ctype) in table_cols[tidx]:
            parts.append(f"\"{col}\" {ctype} ,")

        # foreign keys for this table
        fk_parts = []
        for (col_idx, col, _) in table_cols[tidx]:
            if col_idx in fk_map:
                ref_idx = fk_map[col_idx]
                ref_tidx, ref_col = col_names[ref_idx]
                if ref_tidx != -1:
                    fk_parts.append(
                        f"\"{col}\" {col_types[col_idx] if col_types else 'text'} from "
                        f"\"{table_names[ref_tidx]}\" \"{ref_col}\""
                    )

        if fk_parts:
            parts.append("foreign_key: " + " , ".join(fk_parts) + " ,")
        else:
            parts.append("foreign_key: ")

        # primary keys for this table
        pk_cols = []
        for (col_idx, col, _) in table_cols[tidx]:
            if col_idx in pk_set:
                pk_cols.append(f"\"{col}\"")
        if pk_cols:
            parts.append("primary key: " + " ".join(pk_cols))
        else:
            parts.append("primary key: ")

        chunks.append(" ".join(parts))

    return " [SEP] ".join(chunks)

def spider_schema_to_struct(tables_json, db_id: str):
    """
    Returns:
      schema_tables: dict[table_name] -> list[column_name]
      foreign_keys: list[(from_table.col, to_table.col)]
    """
    # find the db schema record
    schema = None
    for t in tables_json:
        if t["db_id"] == db_id:
            schema = t
            break
    if schema is None:
        raise ValueError(f"db_id not found: {db_id}")

    table_names = schema["table_names_original"]              # list[str]
    col_names = schema["column_names_original"]               # list[[table_idx, col]]
    foreign = schema.get("foreign_keys", [])                  # list[[col_idx_a, col_idx_b]]

    # Build table -> columns
    schema_tables = {name: [] for name in table_names}
    for (tidx, col) in col_names:
        if tidx == -1:
            continue
        schema_tables[table_names[tidx]].append(col)

    # Build foreign keys as "A.x -> B.y"
    foreign_keys = []
    for a, b in foreign:
        a_tidx, a_col = col_names[a]
        b_tidx, b_col = col_names[b]
        if a_tidx == -1 or b_tidx == -1:
            continue
        foreign_keys.append(
            (f"{table_names[a_tidx]}.{a_col}", f"{table_names[b_tidx]}.{b_col}")
        )

    return schema_tables, foreign_keys


def spider_schema_to_ddl(schema_tables: dict, foreign_keys: list[tuple[str, str]]):
    ddl_lines = []
    for table, cols in schema_tables.items():
        col_defs = ",\n".join([f'  "{c}" TEXT' for c in cols])
        ddl_lines.append(f'CREATE TABLE "{table}" (\n{col_defs}\n);')

    if foreign_keys:
        ddl_lines.append("-- Foreign Keys:")
        for a, b in foreign_keys:
            ddl_lines.append(f"-- {a} -> {b}")

    return "\n\n".join(ddl_lines)
def agreement_scores(model_atoms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Given {model_name: atoms}, compute:
    - per-model confidence = avg similarity to other models
    - overall agreement = avg pairwise similarity
    - per-model per-atom-type avg similarity (optional useful for UI)
    """
    models = list(model_atoms.keys())
    n = len(models)
    if n < 2:
        # not meaningful with 1 model
        only = models[0] if models else None
        return {
            "per_model": {only: 0.5} if only else {},
            "overall": 0.5,
            "per_model_breakdown": {only: {k: 0.5 for k in ATOM_WEIGHTS}} if only else {},
        }

    # pairwise similarities
    pair_sims = {}
    for i in range(n):
        for j in range(i + 1, n):
            mi, mj = models[i], models[j]
            s, per = atom_similarity(model_atoms[mi], model_atoms[mj])
            pair_sims[(mi, mj)] = (s, per)

    # overall agreement
    overall = sum(s for (s, _) in pair_sims.values()) / len(pair_sims)

    # per-model
    per_model = {}
    per_model_breakdown = {}

    for m in models:
        sims = []
        per_type_acc = {k: 0.0 for k in ATOM_WEIGHTS}
        count = 0

        for (a, b), (s, per) in pair_sims.items():
            if m in (a, b):
                sims.append(s)
                for k in ATOM_WEIGHTS:
                    per_type_acc[k] += per[k]
                count += 1

        per_model[m] = sum(sims) / len(sims) if sims else 0.0
        per_model_breakdown[m] = {k: (per_type_acc[k] / count if count else 0.0) for k in ATOM_WEIGHTS}

    return {
        "per_model": per_model,
        "overall": overall,
        "per_model_breakdown": per_model_breakdown,
    }

# -----------------------------
# Streamlit model loaders (cached)
# -----------------------------
@st.cache_resource
def load_t5():
    tok = AutoTokenizer.from_pretrained(T5_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        T5_MODEL_NAME,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    model.eval()
    return tok, model

@st.cache_resource
def load_sqlcoder():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(SQLCODER_ID, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        SQLCODER_ID,
        quantization_config=bnb_config,
        device_map={"": 0} if torch.cuda.is_available() else "auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    return tok, model

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="NL2SQL Atom Agreement Demo", layout="wide")
st.title("Explainable NL→SQL Demo: SQL + Atoms + Cross-Model Agreement")

left, right = st.columns([1.1, 1.0])

with left:
    st.subheader("Inputs")
    schema = st.text_area(
        "Schema (text shown to the model)",
        value='Tables:\nStudent(StuID, Age)\nHas_Pet(StuID, PetID)\n',
        height=180
    )
    schema_str = format_schema_model_style(schema)

    schema_tables, foreign_keys = spider_schema_to_struct(tables, db_id)
    schema_ddl = spider_schema_to_ddl(schema_tables, foreign_keys)
    question = st.text_input(
        "Natural language question",
        value='Find number of pets owned by students who are older than 20.'
    )

with right:
    st.subheader("Models")
    use_ollama = st.checkbox("Ollama", value=True)
    ollama_model = st.text_input("Ollama model tag", value=DEFAULT_OLLAMA_MODEL)

    use_t5 = st.checkbox("T5-LM (local HF)", value=False)
    use_sqlcoder = st.checkbox("SQLCoder (local HF, 4-bit)", value=False)

    st.caption("Tip: enable only what you have set up locally. Ollama needs `ollama serve` running.")

run = st.button("Generate SQL + Atoms + Confidence")

if run:
    if not question.strip():
        st.error("Please enter a question.")
        st.stop()
    if not schema.strip():
        st.error("Please enter a schema.")
        st.stop()

    outputs: Dict[str, str] = {}
    atoms_by_model: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}

    with st.spinner("Generating SQL..."):
        # Ollama
        if use_ollama:
            try:
                prompt = build_sql_only_prompt(question, schema)
                sql = call_ollama(prompt, ollama_model).strip()
                sql = sql.split("\n\n")[0].strip()
                if not sql.endswith(";"):
                    sql += ";"
                outputs[f"Ollama({ollama_model})"] = sql
            except Exception as e:
                errors[f"Ollama({ollama_model})"] = str(e)

        # T5
        if use_t5:
            try:
                t5_tok, t5_model = load_t5()
                prompt = t5_prompt(question, schema)
                inputs = t5_tok(prompt, return_tensors="pt", truncation=True).to(DEVICE)
                with torch.inference_mode():
                    out = t5_model.generate(**inputs, max_new_tokens=128, num_beams=1, do_sample=False)
                sql = t5_tok.decode(out[0], skip_special_tokens=True).strip()
                sql = sql.split("\n\n")[0].strip()
                if not sql.endswith(";"):
                    sql += ";"
                outputs["T5LM"] = sql
            except Exception as e:
                errors["T5LM"] = str(e)

        # SQLCoder (expects DDL-ish schema; for now we just pass your schema text as-is)
        if use_sqlcoder:
            try:
                sc_tok, sc_model = load_sqlcoder()
                sql = call_sqlcoder(question, schema, sc_tok, sc_model, max_new_tokens=128).strip()
                sql = sql.split("\n\n")[0].strip()
                if not sql.endswith(";"):
                    sql += ";"
                outputs["SQLCoder"] = sql
            except Exception as e:
                errors["SQLCoder"] = str(e)

    if errors:
        st.subheader("Model Errors")
        for k, v in errors.items():
            st.error(f"{k}: {v}")

    if not outputs:
        st.warning("No outputs generated (all models failed or none selected).")
        st.stop()

    # Parse atoms
    with st.spinner("Extracting atoms..."):
        for name, sql in outputs.items():
            try:
                atoms_by_model[name] = extract_atoms(sql)
            except Exception as e:
                errors[name] = f"Atom parse failed: {e}"

    # Agreement confidence
    agree = agreement_scores(atoms_by_model)
    per_model_conf = agree["per_model"]
    overall = agree["overall"]
    breakdown = agree["per_model_breakdown"]

    st.subheader("Agreement Summary")
    st.write(f"**Overall cross-model atom agreement:** `{overall:.3f}`")
    st.write("**Per-model confidence (avg atom agreement vs others):**")
    st.json({k: round(v, 3) for k, v in sorted(per_model_conf.items(), key=lambda kv: kv[1], reverse=True)})

    # Display per model
    st.subheader("Per-Model Outputs")
    for name in sorted(outputs.keys(), key=lambda k: per_model_conf.get(k, 0), reverse=True):
        conf = per_model_conf.get(name, 0.0)
        with st.expander(f"{name}  |  confidence={conf:.3f}", expanded=True):
            st.code(outputs[name], language="sql")
            st.markdown("**Atoms**")
            st.json(atoms_by_model[name])

            st.markdown("**Atom-type agreement breakdown (avg vs others)**")
            st.json({k: round(v, 3) for k, v in breakdown.get(name, {}).items()})

    # Optional: show pairwise diffs idea (very helpful in demo)
    st.subheader("Quick Atom Diff (Columns / Predicates)")
    models = list(atoms_by_model.keys())
    if len(models) >= 2:
        a = st.selectbox("Model A", models, index=0)
        b = st.selectbox("Model B", models, index=1)

        colsA, colsB = set(atoms_by_model[a]["columns"]), set(atoms_by_model[b]["columns"])
        predA, predB = set(atoms_by_model[a]["predicates"]), set(atoms_by_model[b]["predicates"])

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Columns only in {a}**")
            st.write(sorted(list(colsA - colsB)) or ["(none)"])
            st.markdown(f"**Predicates only in {a}**")
            st.write(sorted(list(predA - predB)) or ["(none)"])
        with c2:
            st.markdown(f"**Columns only in {b}**")
            st.write(sorted(list(colsB - colsA)) or ["(none)"])
            st.markdown(f"**Predicates only in {b}**")
            st.write(sorted(list(predB - predA)) or ["(none)"])
