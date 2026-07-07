import json
import sqlglot
from sqlglot import exp
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, BitsAndBytesConfig, AutoModelForCausalLM
import requests
import random

DEV_JSON = "dev.json"
TABLES_JSON = "tables.json"
MODEL_NAME = "gaussalgo/T5-LM-Large-text2sql-spider"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"

SQLCODER_ID = "defog/sqlcoder-7b-2"



def call_ollama(prompt: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        # optional knobs:
        # "options": {"temperature": 0.0}
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["response"]

def build_ollama_prompt(question: str, schema_str: str) -> str:
    return (
        "You are a text-to-SQL model for SQLite.\n"
        "Use ONLY table and column names that appear in the schema.\n"
        "Do NOT invent names.\n"
        "Return ONLY one SQL query. No explanation.\n\n"
        f"Question: {question}\n"
        f"Schema: {schema_str}\n"
        "SQL:"
    )

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def find_schema(tables, db_id):
    for t in tables:
        if t["db_id"] == db_id:
            return t
    raise ValueError(f"db_id not found: {db_id}")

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



def split_and(expr):
    if isinstance(expr, exp.And):
        return split_and(expr.left) + split_and(expr.right)
    return [expr]

def extract_atoms(sql: str):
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

    # Tables
    for t in ast.find_all(exp.Table):
        if t.name:
            atoms["tables"].add(t.name.lower())

    # Columns
    for c in ast.find_all(exp.Column):
        if c.table:
            atoms["columns"].add(f"{c.table.lower()}.{c.name.lower()}")
        else:
            atoms["columns"].add(c.name.lower())

    # Aggregations + DISTINCT
    for f in ast.find_all(exp.Func):
        if f.name:
            name = f.name.upper()
            if name in {"COUNT", "SUM", "AVG", "MIN", "MAX"}:
                atoms["aggregations"].add(name)

    atoms["distinct"] = any(True for _ in ast.find_all(exp.Distinct))

    # WHERE predicates
    where = ast.args.get("where")
    if where:
        for cond in split_and(where.this):
            atoms["predicates"].add(cond.sql(dialect="sqlite"))

    # HAVING predicates (optional but useful)
    having = ast.args.get("having")
    if having:
        for cond in split_and(having.this):
            atoms["predicates"].add(cond.sql(dialect="sqlite"))

    # JOIN conditions
    for j in ast.find_all(exp.Join):
        on_expr = j.args.get("on")
        if on_expr:
            atoms["joins"].add(on_expr.sql(dialect="sqlite"))

    # GROUP BY
    group = ast.args.get("group")
    if group:
        for g in group.expressions:
            atoms["group_by"].add(g.sql(dialect="sqlite"))

    # ORDER BY
    order = ast.args.get("order")
    if order:
        for o in order.expressions:
            atoms["order_by"].add(o.sql(dialect="sqlite"))

    # LIMIT
    limit = ast.args.get("limit")
    if limit and limit.this:
        atoms["limit"] = limit.this.sql(dialect="sqlite")

    return atoms


def T5LM_prompt(question, schema_str):
    return (
        f"Question: {question}\n"
        f"Schema: {schema_str}\n"
    )
_SQLCODER_CACHE = {}

def call_sqlcoder_cached(question, schema_ddl, tokenizer, model):
    key = (question.strip(), schema_ddl.strip())
    if key in _SQLCODER_CACHE:
        return _SQLCODER_CACHE[key]

    sql = call_sqlcoder(question, schema_ddl, tokenizer, model, max_new_tokens=128)
    _SQLCODER_CACHE[key] = sql
    return sql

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

    if "[SQL]" in text:
        sql = text.split("[SQL]", 1)[1].strip()
    else:
        sql = text.strip()

    # cut off if it continues
    sql = sql.split("\n\n")[0].strip()
    return sql
def sql_features(sql: str):
    ast = sqlglot.parse_one(sql, read="sqlite")

    tables = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}

    cols = []
    for c in ast.find_all(exp.Column):
        if c.table:
            cols.append(f"{c.table.lower()}.{c.name.lower()}")
        else:
            cols.append(c.name.lower())
    aggs = []
    if any(True for _ in ast.find_all(exp.Count)):
        aggs.append("COUNT")
    if any(True for _ in ast.find_all(exp.Sum)):
        aggs.append("SUM")
    if any(True for _ in ast.find_all(exp.Avg)):
        aggs.append("AVG")
    if any(True for _ in ast.find_all(exp.Min)):
        aggs.append("MIN")
    if any(True for _ in ast.find_all(exp.Max)):
        aggs.append("MAX")

    # count target info
    count_star = False
    count_col = False
    count_distinct = False

    for cnt in ast.find_all(exp.Count):
        count_distinct = any(True for _ in cnt.find_all(exp.Distinct))
        args = list(cnt.expressions)
        if args and isinstance(args[0], exp.Star):
            count_star = True
        else:
            count_col = True
        break

    joins = []
    join_missing_on = 0
    for j in ast.find_all(exp.Join):
        on_expr = j.args.get("on")
        joins.append(on_expr.sql(dialect="sqlite").lower() if on_expr else None)
        if on_expr is None:
            join_missing_on += 1

    has_where = ast.args.get("where") is not None
    has_having = ast.args.get("having") is not None
    has_group = ast.args.get("group") is not None
    has_order = ast.args.get("order") is not None
    has_limit = ast.args.get("limit") is not None
    has_distinct = any(True for _ in ast.find_all(exp.Distinct))

    return {
        "tables": tables,
        "cols": cols,
        "aggs": aggs,
        "count_star": count_star,
        "count_col": count_col,
        "count_distinct": count_distinct,
        "num_tables": len(tables),
        "num_joins": len(joins),
        "join_missing_on": join_missing_on,
        "has_where": has_where,
        "has_having": has_having,
        "has_group": has_group,
        "has_order": has_order,
        "has_limit": has_limit,
        "has_distinct": has_distinct,
    }

def h_count_specificity(feat):
    if "COUNT" not in feat["aggs"]:
        return 0.0, None
    if feat["count_distinct"]:
        return +0.20, "COUNT(DISTINCT …) is more specific"
    if feat["count_star"]:
        return -0.15, "COUNT(*) is less grounded than COUNT(col)"
    return +0.10, "COUNT(col) is grounded"

def h_join_has_on(feat):
    if feat["num_joins"] == 0:
        return 0.0, None
    if feat["join_missing_on"] > 0:
        return -0.40, "JOIN without ON is suspicious (cartesian risk)"
    return +0.10, "JOIN has ON condition(s)"

def h_multitable_no_join(feat):
    if feat["num_tables"] >= 2 and feat["num_joins"] == 0:
        return -0.30, "Multiple tables referenced but no JOIN found"
    return 0.0, None


HEURISTICS = [
    h_count_specificity,
    h_join_has_on,
    h_multitable_no_join,
]

def score_sql_simple(sql: str):
    feat = sql_features(sql)
    score = 0.50
    reasons = []

    for h in HEURISTICS:
        delta, reason = h(feat)
        score += delta
        if reason:
            reasons.append(reason)

    score = max(0.0, min(1.0, score))
    return score, reasons, feat

def rank_sqls(sqls: dict):
    results = {}
    reasons = {}
    feats = {}
    for name, q in sqls.items():
        s, r, f = score_sql_simple(q)
        results[name] = s
        reasons[name] = r
        feats[name] = f

    ranked = sorted(results.items(), key=lambda kv: kv[1], reverse=True)
    return ranked, results, reasons, feats

def main():
    dev = load_json(DEV_JSON)
    tables = load_json(TABLES_JSON)

    # ---- pick 5 random examples ----
    random.seed(42)  # so results are reproducible; remove if you want truly random
    idxs = random.sample(range(len(dev)), 5)

    print("DEVICE:", DEVICE)
    print("Testing indices:", idxs)

    # ---- load T5 ONCE ----
    t5_tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    t5_model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    t5_model.eval()

    # ---- load SQLCoder ONCE ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    sqlcoder_tokenizer = AutoTokenizer.from_pretrained(SQLCODER_ID, use_fast=True)
    sqlcoder_model = AutoModelForCausalLM.from_pretrained(
        SQLCODER_ID,
        quantization_config=bnb_config,
        device_map={"": 0},        # GPU 0
        torch_dtype=torch.float16,
    )
    sqlcoder_model.eval()

    # ---- loop over the 5 examples ----
    for k, idx in enumerate(idxs, start=1):
        ex = dev[idx]
        question = ex["question"]
        db_id = ex["db_id"]

        schema = find_schema(tables, db_id)
        print("schema:", schema)
        schema_str = format_schema_model_style(schema)
        print("schema_str:", schema_str)
        schema_tables, foreign_keys = spider_schema_to_struct(tables, db_id)
        schema_ddl = spider_schema_to_ddl(schema_tables, foreign_keys)
        print("schema_ddl:", schema_ddl)
        prompt = T5LM_prompt(question, schema_str)

        # ---- T5 generate (faster settings recommended) ----
        inputs = t5_tok(prompt, return_tensors="pt", truncation=True).to(DEVICE)
        with torch.inference_mode():
            out = t5_model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=1,
                do_sample=False,
            )
        t5_sql = t5_tok.decode(out[0], skip_special_tokens=True).strip()

        # ---- Ollama ----
        ollama_prompt = build_ollama_prompt(question, schema_str)
        ollama_sql = call_ollama(ollama_prompt).strip()

        # ---- SQLCoder (cached) ----
        sqlcoder_sql = call_sqlcoder_cached(
            question, schema_ddl, sqlcoder_tokenizer, sqlcoder_model
        ).strip()

        # ---- rank ----
        sqls = {"T5LM": t5_sql, "Ollama": ollama_sql, "SQLCoder": sqlcoder_sql}
        ranked, scores, reasons, feats = rank_sqls(sqls)

        # ---- print report ----
        print("\n" + "=" * 80)
        print(f"[{k}/5] idx={idx}  db_id={db_id}")
        print("Question:", question)

        for name, sc in ranked:
            print(f"\n  [{name}] score={sc:.2f}")
            if reasons[name]:
                for r in reasons[name]:
                    print("   -", r)
            f = feats[name]
            print(f"   tables={sorted(list(f['tables']))} joins={f['num_joins']} "
                  f"aggs={f['aggs']} count_star={f['count_star']} count_distinct={f['count_distinct']} "
                  f"order={f['has_order']} limit={f['has_limit']}")
            print("   SQL:", sqls[name])

        print("\n  RANKING:", ranked)

if __name__ == "__main__":
    main()
