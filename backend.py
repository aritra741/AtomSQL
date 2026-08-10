import json
import os
import re
from dataclasses import asdict
import torch
import requests
from dataclasses import dataclass

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM, BitsAndBytesConfig

from typing import Dict, Any, Tuple, List , Set, Optional
from collections import defaultdict

ATOM_TYPES = ["select", "tables", "joins", "predicates", "group_by", "having", "order_by", "limit"]
import sqlglot
from sqlglot import exp
import hashlib

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OLLAMA_URL = "http://localhost:11434/api/generate"
BETA = 2.0
LAMBDA_MODEL_PREF = 0.15
TOPK_MEMORY = 5
MEMORY_STORE_PATH = "memory_store.json"
DEFAULT_T5 = "gaussalgo/T5-LM-Large-text2sql-spider"
DEFAULT_SQLCODER = "defog/sqlcoder-7b-2"
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b-instruct")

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
        return MemoryStore(
            rows=[],
            model_pref=MODEL_PREF_DEFAULTS.copy()
        )

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    rows = [MemoryRow(**r) for r in raw.get("rows", [])]
    raw_pref = raw.get("model_pref", {})
    model_pref = MODEL_PREF_DEFAULTS.copy()
    for key, value in raw_pref.items():
        model_pref[canonical_model_name(key)] = value
    return MemoryStore(rows=rows, model_pref=model_pref)


def save_memory_store(store: MemoryStore, path: str = MEMORY_STORE_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows": [asdict(r) for r in store.rows],
                "model_pref": store.model_pref,
            },
            f,
            indent=2,
        )

def extract_nl_atoms(question: str) -> List[str]:
    """
    Extract phrase-level NL atoms so alignment runs over semantic chunks.
    """
    q = " ".join(question.lower().strip().split())
    if not q:
        return []

    atoms: List[str] = []
    seen: Set[str] = set()
    covered_tokens: Set[str] = set()

    def push(text: str):
        text = text.strip()
        if text and text not in seen:
            atoms.append(text)
            seen.add(text)
            parts = [p for p in text.split() if not p.isdigit()]
            if len(parts) > 1:
                covered_tokens.update(parts)

    phrase_patterns = [
        r"\bat least\s+\d+\s+\w+\b",
        r"\bmore than\s+\d+\s+\w+\b",
        r"\bless than\s+\d+\s+\w+\b",
        r"\bexactly\s+\d+\s+\w+\b",
        r"\bnumber of\s+\w+\b",
        r"\bcount of\s+\w+\b",
        r"\baverage\s+\w+\b",
        r"\bone\s+\w+\b",
        r"\btwo\s+\w+\b",
        r"\bthree\s+\w+\b",
        r"\bfour\s+\w+\b",
        r"\bfive\s+\w+\b",
    ]
    phrase_token_spans: Set[int] = set()
    for pattern in phrase_patterns:
        for match in re.finditer(pattern, q):
            phrase = match.group(0)
            push(phrase)
            for tok in phrase.split():
                if tok not in NUMBER_WORDS and not tok.isdigit():
                    phrase_token_spans.add(match.start())

    stopwords = {
        "a", "an", "the", "and", "or", "of", "for", "to", "with",
        "that", "which", "is", "are", "was", "were", "be", "find", "list", "get",
        "give", "me", "all", "please",
    }

    token_matches = list(re.finditer(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+", q))
    phrase_covered_ranges = []
    for pattern in phrase_patterns:
        phrase_covered_ranges.extend((m.start(), m.end()) for m in re.finditer(pattern, q))

    def in_phrase_range(start: int) -> bool:
        for a, b in phrase_covered_ranges:
            if a <= start < b:
                return True
        return False

    for match in token_matches:
        token = match.group(0)
        if token in stopwords:
            continue
        if token in covered_tokens:
            continue
        if in_phrase_range(match.start()) and token not in NUMBER_WORDS and not token.isdigit():
            continue
        push(token)

    return atoms

def collect_candidate_sql_atoms(clause_atoms_by_model: Dict[str, Dict[str, List[str]]]) -> List[str]:
    seen = set()
    ordered = []

    for model in clause_atoms_by_model:
        for bucket in CLAUSE_ORDER:
            for atom in clause_atoms_by_model[model].get(bucket, []):
                if atom not in seen:
                    seen.add(atom)
                    ordered.append(atom)

    return ordered

def tokenize_soft(s: str) -> Set[str]:
    s = s.lower()
    for ch in "()[],=<>._'\"":
        s = s.replace(ch, " ")
    return {tok for tok in s.split() if tok}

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


def singularize_token(token: str) -> str:
    if token.endswith("ies") and len(token) > 3:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def expand_token_variants(tokens: Set[str]) -> Set[str]:
    expanded = set(tokens)
    for token in list(tokens):
        expanded.add(singularize_token(token))
    return {tok for tok in expanded if tok}


def normalize_number_token(token: str) -> Optional[int]:
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token)


def infer_bucket_from_clause_atom(sql_atom: str) -> Optional[str]:
    for b in CLAUSE_ORDER:
        if sql_atom.startswith(f"({b.upper()} "):
            return b
    return None


def extract_atom_body(sql_atom: str) -> str:
    bucket = infer_bucket_from_clause_atom(sql_atom)
    if not bucket:
        return sql_atom.lower()
    prefix = f"({bucket.upper()} "
    if sql_atom.startswith(prefix) and sql_atom.endswith(")"):
        return sql_atom[len(prefix):-1].strip().lower()
    return sql_atom.lower()


def build_schema_concept_map(schema_json: Dict[str, Any]) -> Dict[str, Set[str]]:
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


def atom_matches_schema_concept(nl_tokens: Set[str], atom_body: str, schema_concepts: Dict[str, Set[str]]) -> bool:
    body_tokens = expand_token_variants(tokenize_soft(atom_body))
    for token in nl_tokens:
        if schema_concepts.get(token, set()) & body_tokens:
            return True
    return False


def semantic_candidate_score(
    nl_atom: str,
    sql_atom: str,
    schema_concepts: Dict[str, Set[str]],
) -> float:
    nl = nl_atom.lower().strip()
    if not nl:
        return 0.0

    bucket = infer_bucket_from_clause_atom(sql_atom)
    atom_body = extract_atom_body(sql_atom)
    nl_tokens = expand_token_variants(tokenize_soft(nl))
    score = 0.0

    nums = [normalize_number_token(tok) for tok in nl_tokens]
    nums = [n for n in nums if n is not None]
    has_num = bool(nums)
    quantified_phrase = has_num and len([tok for tok in nl_tokens if normalize_number_token(tok) is None]) > 0

    if bucket == "limit":
        if nl_tokens & {"older", "oldest", "younger", "youngest"}:
            score = max(score, 0.0)
        if any(word in nl_tokens for word in {"show", "top", "first", "last"}) and has_num:
            if any(str(n) in atom_body for n in nums):
                score = max(score, 1.0)
        elif has_num and any(str(n) in atom_body for n in nums):
            score = max(score, 0.8)

    if bucket == "order_by":
        if nl_tokens & {"older", "oldest", "younger", "youngest", "newest", "latest", "highest", "lowest"}:
            score = max(score, 1.15 if has_num else 0.95)

    if bucket == "where":
        if nl_tokens & {"older", "oldest", "younger", "youngest", "newest", "latest"}:
            score = max(score, 0.9)
        if has_num and any(str(n) in atom_body for n in nums):
            score = max(score, 0.75)
        if any(phrase in nl for phrase in ["more than", "less than", "at least", "exactly"]):
            score = max(score, 0.8)

    if bucket == "having":
        if "two pets" in nl and "count" in atom_body and "2" in atom_body:
            score = max(score, 1.85)
        if has_num and any(str(n) in atom_body for n in nums):
            score = max(score, 0.95)
        if any(word in nl_tokens for word in {"count", "number", "pet", "pets", "student", "students"}):
            score = max(score, 0.7)
        if any(phrase in nl for phrase in ["at least", "more than", "less than", "exactly"]):
            score = max(score, 0.88)
        if quantified_phrase and "count" in atom_body and any(str(n) in atom_body for n in nums):
            score = max(score, 1.6)

    if bucket == "group_by":
        if any(word in nl_tokens for word in {"per", "each", "every", "by"}):
            score = max(score, 0.85)

    if bucket == "select":
        if any(word in nl_tokens for word in {"show", "list", "find"}):
            score = max(score, 0.72)
        if any(phrase in nl for phrase in ["number of", "count of", "average"]):
            score = max(score, 0.8)
        if atom_matches_schema_concept(nl_tokens, atom_body, schema_concepts):
            score = max(score, 0.6)
        if quantified_phrase:
            score = min(score, 0.08 if score > 0 else 0.0)

    if bucket in {"from", "join"}:
        if atom_matches_schema_concept(nl_tokens, atom_body, schema_concepts):
            score = max(score, 0.7)
        if bucket == "join" and any(word in nl_tokens for word in {"with", "who", "have", "has"}):
            score = max(score, 0.55)
        if quantified_phrase:
            score = min(score, 0.05 if score > 0 else 0.0)

    if score == 0.0 and atom_matches_schema_concept(nl_tokens, atom_body, schema_concepts):
        score = 0.45

    return score

def build_M_raw_and_M(
    nl_atoms: List[str],
    sql_atoms: List[str],
    clause_atom_support: Dict[Tuple[str, str], Dict[str, Any]],
    schema_json: Dict[str, Any],
) -> Tuple[List[List[float]], List[List[float]], Dict[str, List[str]]]:
    """
    Paper-style alignment:
      - enumerate semantic candidate SQL atoms for each NL atom
      - use cross-model support fraction as M_raw on candidates only
      - normalize each row to get M
    """
    num_models = max([info.get("support", 1) for info in clause_atom_support.values()] + [1])
    schema_concepts = build_schema_concept_map(schema_json)
    candidate_map: Dict[str, List[str]] = {}
    M_raw = []
    M = []

    for nl in nl_atoms:
        raw_row = []
        candidates_for_nl = []
        for sql_atom in sql_atoms:
            bucket = infer_bucket_from_clause_atom(sql_atom)
            if bucket is None:
                raw_row.append(0.0)
                continue

            candidate_score = semantic_candidate_score(nl, sql_atom, schema_concepts)
            if candidate_score <= 0.0:
                raw_row.append(0.0)
                continue

            support = clause_atom_support.get((bucket, sql_atom), {}).get("support", 1)
            score = candidate_score * (support / max(num_models, 1))
            candidates_for_nl.append(sql_atom)

            raw_row.append(score)

        row_sum = sum(raw_row)
        if row_sum > 0:
            norm_row = [x / row_sum for x in raw_row]
        else:
            norm_row = [0.0] * len(sql_atoms)

        candidate_map[nl] = candidates_for_nl
        M_raw.append(raw_row)
        M.append(norm_row)

    return M_raw, M, candidate_map

def build_confidence_matrix(M_raw: List[List[float]], P: List[List[float]]) -> List[List[float]]:
    """
    Pairwise confidence for UI.
    Keeps both:
      - raw cross-model agreement strength
      - final preference-adjusted belief
    """
    C = []
    for i in range(len(M_raw)):
        row = []
        for j in range(len(M_raw[i])):
            row.append(M_raw[i][j] * P[i][j])
        C.append(row)
    return C

def normalize_list(xs: List[float]) -> List[float]:
    if not xs:
        return []
    mx = max(xs)
    if mx <= 1e-12:
        return [0.0 for _ in xs]
    return [x / mx for x in xs]


def build_ui_alignment_payload(
    nl_atoms: List[str],
    sql_atoms: List[str],
    C: List[List[float]],
    topk_links: int = 3,
    min_link_conf: float = 1e-6,
    preferred_sql_atoms: Optional[List[str]] = None,
    schema_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Builds hover-friendly NL <-> SQL link payload.
    """
    n = len(nl_atoms)
    m = len(sql_atoms)

    preferred_set = set(preferred_sql_atoms or [])
    preferred_indices = [j for j, atom in enumerate(sql_atoms) if atom in preferred_set] if preferred_set else list(range(m))
    schema_concepts = build_schema_concept_map(schema_json or {})
    primary_scores: Dict[Tuple[int, int], float] = {}
    nl_to_primary_sql: Dict[int, int] = {}
    sql_to_primary_nl: Dict[int, int] = {}

    if preferred_indices and n:
        semantic_scores = {
            (i, j): semantic_candidate_score(nl_atoms[i], sql_atoms[j], schema_concepts)
            for i in range(n)
            for j in preferred_indices
        }
        hybrid_scores = {
            (i, j): (semantic_scores[(i, j)] * 4.0) + C[i][j]
            for i in range(n)
            for j in preferred_indices
        }
        min_primary_score = 0.55
        candidate_pairs: List[Tuple[float, float, int, int]] = []
        for i in range(n):
            for j in preferred_indices:
                sem = semantic_scores[(i, j)]
                hyb = hybrid_scores[(i, j)]
                if sem <= 0.0 or hyb < min_primary_score:
                    continue
                candidate_pairs.append((hyb, C[i][j], i, j))

        candidate_pairs.sort(key=lambda x: (x[0], x[1], -x[2], -x[3]), reverse=True)

        used_nl: Set[int] = set()
        used_sql: Set[int] = set()
        for hyb, _, i, j in candidate_pairs:
            if i in used_nl or j in used_sql:
                continue
            used_nl.add(i)
            used_sql.add(j)
            nl_to_primary_sql[i] = j
            sql_to_primary_nl[j] = i
            primary_scores[(i, j)] = hyb

    nl_conf_raw = []
    for i in range(n):
        row_max = max(C[i]) if C[i] else 0.0
        primary_j = nl_to_primary_sql.get(i)
        if primary_j is not None:
            row_max = max(row_max, primary_scores.get((i, primary_j), 0.0))
        nl_conf_raw.append(row_max)

    sql_conf_raw = []
    for j in range(m):
        col_sum = sum(C[i][j] for i in range(n))
        primary_i = sql_to_primary_nl.get(j)
        if primary_i is not None:
            col_sum = max(col_sum, primary_scores.get((primary_i, j), 0.0))
        sql_conf_raw.append(col_sum)

    nl_conf = normalize_list(nl_conf_raw)
    sql_conf = normalize_list(sql_conf_raw)

    nl_items = []
    for i, tok in enumerate(nl_atoms):
        linked = []
        for j, sql_atom in enumerate(sql_atoms):
            if C[i][j] > min_link_conf:
                linked.append({
                    "sql_index": j,
                    "sql_atom": sql_atom,
                    "confidence": C[i][j],
                })
        linked.sort(key=lambda x: x["confidence"], reverse=True)
        linked = linked[:topk_links]
        primary_j = nl_to_primary_sql.get(i)
        if primary_j is not None and not any(link["sql_index"] == primary_j for link in linked):
            linked.insert(0, {
                "sql_index": primary_j,
                "sql_atom": sql_atoms[primary_j],
                "confidence": primary_scores.get((i, primary_j), 0.0),
            })
            linked = linked[:topk_links]

        nl_items.append({
            "id": f"nl_{i}",
            "index": i,
            "text": tok,
            "confidence_raw": nl_conf_raw[i],
            "confidence": nl_conf[i],
            "links": linked,
            "primary_sql_index": primary_j,
            "primary_sql_atom": sql_atoms[primary_j] if primary_j is not None else None,
            "primary_confidence": primary_scores.get((i, primary_j), 0.0) if primary_j is not None else 0.0,
        })

    sql_items = []
    for j, atom in enumerate(sql_atoms):
        linked = []
        for i, nl_atom in enumerate(nl_atoms):
            if C[i][j] > min_link_conf:
                linked.append({
                    "nl_index": i,
                    "nl_atom": nl_atom,
                    "confidence": C[i][j],
                })
        linked.sort(key=lambda x: x["confidence"], reverse=True)
        linked = linked[:topk_links]
        primary_i = sql_to_primary_nl.get(j)
        if primary_i is not None and not any(link["nl_index"] == primary_i for link in linked):
            linked.insert(0, {
                "nl_index": primary_i,
                "nl_atom": nl_atoms[primary_i],
                "confidence": primary_scores.get((primary_i, j), 0.0),
            })
            linked = linked[:topk_links]

        sql_items.append({
            "id": f"sql_{j}",
            "index": j,
            "text": atom,
            "confidence_raw": sql_conf_raw[j],
            "confidence": sql_conf[j],
            "links": linked,
            "primary_nl_index": primary_i,
            "primary_nl_atom": nl_atoms[primary_i] if primary_i is not None else None,
            "primary_confidence": primary_scores.get((primary_i, j), 0.0) if primary_i is not None else 0.0,
        })

    return {
        "nl_items": nl_items,
        "sql_items": sql_items,
    }


def similarity_nl_atoms(a: str, b: str) -> float:
    return 1.0 if a == b else 0.0


def build_U(
    nl_atoms: List[str],
    sql_atoms: List[str],
    M: List[List[float]],
    store: MemoryStore,
    topk: int = TOPK_MEMORY,
) -> List[List[float]]:
    U = []

    for i, nl in enumerate(nl_atoms):
        scored_rows = []
        for r in store.rows:
            sim = similarity_nl_atoms(nl, r.nl_atom)
            if sim > 0:
                scored_rows.append((sim, r))

        scored_rows.sort(key=lambda x: x[0], reverse=True)
        scored_rows = scored_rows[:topk]

        if not scored_rows:
            U.append(M[i][:])
            continue

        sim_sum = sum(sim for sim, _ in scored_rows)
        weights = [sim / sim_sum for sim, _ in scored_rows] if sim_sum > 0 else []

        row = []
        for sql_atom in sql_atoms:
            val = 0.0
            for w, (_, mem_row) in zip(weights, scored_rows):
                val += w * mem_row.sql_scores.get(sql_atom, 0.0)
            row.append(val)

        if sum(row) <= 1e-12:
            U.append(M[i][:])
        else:
            s = sum(row)
            U.append([x / s for x in row])

    return U

def compute_P(M: List[List[float]], U: List[List[float]], beta: float = BETA) -> List[List[float]]:
    P = []

    for i in range(len(M)):
        nums = []
        for j in range(len(M[i])):
            nums.append(M[i][j] * (max(U[i][j], 1e-8) ** beta))

        z = sum(nums)
        if z <= 1e-12:
            P.append(M[i][:])
        else:
            P.append([x / z for x in nums])

    return P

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

    for m in models:
        s_atom = aggregate_model_atom_score(m, clause_atoms_by_model, sql_atoms, P)
        pref = normalized_pref.get(m, 0.0)
        s_final = s_atom * (1.0 + lambda_model_pref * pref)

        out[m] = {
            "S_atom": s_atom,
            "Pref": pref,
            "S_final": s_final,
        }

    return out

def update_U_with_click(U: List[List[float]], nl_idx: int, sql_idx: int, boost: float = 0.35) -> List[List[float]]:
    row = U[nl_idx][:]
    row[sql_idx] += boost
    s = sum(row)
    U[nl_idx] = [x / s for x in row]
    return U


def update_H_with_click(store: MemoryStore, nl_atom: str, sql_atom: str, boost: float = 0.35):
    for row in store.rows:
        if row.nl_atom == nl_atom:
            row.sql_scores[sql_atom] = row.sql_scores.get(sql_atom, 0.0) + boost
            total = sum(row.sql_scores.values())
            if total > 0:
                row.sql_scores = {k: v / total for k, v in row.sql_scores.items()}
            return

    store.rows.append(MemoryRow(nl_atom=nl_atom, sql_scores={sql_atom: 1.0}))


def update_model_pref(store: MemoryStore, model_name: str, delta: float = 0.05):
    model_name = canonical_model_name(model_name)
    store.model_pref[model_name] = store.model_pref.get(model_name, 0.0) + delta



def call_ollama(prompt: str, model_name: str = DEFAULT_OLLAMA_MODEL) -> str:
    payload = {"model": model_name, "prompt": prompt, "stream": False}
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["response"]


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


def format_schema_model_style(schema: Dict[str, Any]) -> str:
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
        parts = [f"\"{tname}\""]

        for (col_idx, col, ctype) in table_cols[tidx]:
            parts.append(f"\"{col}\" {ctype} ,")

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
        parts.append("foreign_key: " + (" , ".join(fk_parts) + " ," if fk_parts else ""))

        pk_cols = [f"\"{col}\"" for (col_idx, col, _) in table_cols[tidx] if col_idx in pk_set]
        parts.append("primary key: " + (" ".join(pk_cols) if pk_cols else ""))

        chunks.append(" ".join(parts))

    return " [SEP] ".join(chunks)


def schema_to_struct(schema: Dict[str, Any]) -> Tuple[Dict[str, list], list]:
    table_names = schema["table_names_original"]
    col_names = schema["column_names_original"]
    foreign = schema.get("foreign_keys", [])

    schema_tables = {name: [] for name in table_names}
    for (tidx, col) in col_names:
        if tidx == -1:
            continue
        schema_tables[table_names[tidx]].append(col)

    foreign_keys = []
    for a, b in foreign:
        a_tidx, a_col = col_names[a]
        b_tidx, b_col = col_names[b]
        if a_tidx == -1 or b_tidx == -1:
            continue
        foreign_keys.append((f"{table_names[a_tidx]}.{a_col}", f"{table_names[b_tidx]}.{b_col}"))

    return schema_tables, foreign_keys

from typing import Dict, Any, Tuple, List
def _spider_type_to_sqlite(t: str) -> str:
    t = (t or "").lower()
    if t in {"number", "int", "integer"}:
        return "INTEGER"
    if t in {"float", "real", "double"}:
        return "REAL"
    if t in {"bool", "boolean"}:
        return "INTEGER"  # SQLite convention
    # text / time / others
    return "TEXT"

def struct_to_ddl_typed(schema_tables: Dict[str, list], foreign_keys: list) -> str:
    ddl_lines = []
    for table, cols in schema_tables.items():
        # cols = [(col_name, col_type)]
        col_defs = ",\n".join([f'  "{c}" {_spider_type_to_sqlite(t)}' for (c, t) in cols])
        ddl_lines.append(f'CREATE TABLE "{table}" (\n{col_defs}\n);')

    if foreign_keys:
        ddl_lines.append("-- Foreign Keys:")
        for a, b in foreign_keys:
            ddl_lines.append(f"-- {a} -> {b}")

    return "\n\n".join(ddl_lines)

def schema_to_struct_typed(schema: Dict[str, Any]) -> Tuple[Dict[str, List[Tuple[str,str]]], List[Tuple[str,str]]]:
    """
    Returns:
      schema_tables: dict[table_name] -> list[(col_name, col_type)]
      foreign_keys: list[(from_table.col, to_table.col)]
    """
    table_names = schema["table_names_original"]
    col_names = schema["column_names_original"]
    col_types = schema.get("column_types", [])
    foreign = schema.get("foreign_keys", [])

    schema_tables: Dict[str, List[Tuple[str,str]]] = {name: [] for name in table_names}

    # Build table -> [(col, type)]
    for col_idx, (tidx, col) in enumerate(col_names):
        if tidx == -1:
            continue  # skip the global "*"
        ctype = col_types[col_idx] if col_types and col_idx < len(col_types) else "text"
        schema_tables[table_names[tidx]].append((col, ctype))

    # Foreign keys as "A.x -> B.y"
    foreign_keys: List[Tuple[str,str]] = []
    for a, b in foreign:
        a_tidx, a_col = col_names[a]
        b_tidx, b_col = col_names[b]
        if a_tidx == -1 or b_tidx == -1:
            continue
        foreign_keys.append((f"{table_names[a_tidx]}.{a_col}", f"{table_names[b_tidx]}.{b_col}"))

    return schema_tables, foreign_keys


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

@dataclass
class Models:
    t5_tok: Any
    t5_model: Any
    sqlcoder_tok: Any
    sqlcoder_model: Any


_MODELS: Dict[Tuple[str, str], Models] = {}
_T5_CACHE: Dict[str, Tuple[Any, Any]] = {}
_SQLCODER_CACHE: Dict[str, Tuple[Any, Any]] = {}
_T5_FAILED: Set[str] = set()
_SQLCODER_FAILED: Set[str] = set()


def load_t5(t5_name: str) -> Optional[Tuple[Any, Any]]:
    if t5_name in _T5_CACHE:
        return _T5_CACHE[t5_name]
    if t5_name in _T5_FAILED:
        return None
    try:
        print(f"[models] Loading T5: {t5_name} on {DEVICE}...")
        t5_tok = AutoTokenizer.from_pretrained(t5_name)
        t5_model = AutoModelForSeq2SeqLM.from_pretrained(
            t5_name,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        ).to(DEVICE)
        t5_model.eval()
        _T5_CACHE[t5_name] = (t5_tok, t5_model)
        print("[models] T5 ready.")
        return _T5_CACHE[t5_name]
    except Exception as e:
        _T5_FAILED.add(t5_name)
        print(f"[models] T5 unavailable ({e})")
        return None


def load_sqlcoder(sqlcoder_id: str) -> Optional[Tuple[Any, Any]]:
    if sqlcoder_id in _SQLCODER_CACHE:
        return _SQLCODER_CACHE[sqlcoder_id]
    if sqlcoder_id in _SQLCODER_FAILED:
        return None
    if DEVICE != "cuda":
        # 4-bit bitsandbytes path is CUDA-only; full-precision 7B is too heavy for demo.
        print("[models] SQLCoder skipped (requires CUDA + bitsandbytes).")
        _SQLCODER_FAILED.add(sqlcoder_id)
        return None
    try:
        print(f"[models] Loading SQLCoder: {sqlcoder_id}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        sqlcoder_tok = AutoTokenizer.from_pretrained(sqlcoder_id, use_fast=True)
        sqlcoder_model = AutoModelForCausalLM.from_pretrained(
            sqlcoder_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.float16,
        )
        sqlcoder_model.eval()
        _SQLCODER_CACHE[sqlcoder_id] = (sqlcoder_tok, sqlcoder_model)
        print("[models] SQLCoder ready.")
        return _SQLCODER_CACHE[sqlcoder_id]
    except Exception as e:
        _SQLCODER_FAILED.add(sqlcoder_id)
        print(f"[models] SQLCoder unavailable ({e})")
        return None


def get_models(t5_name: str, sqlcoder_id: str) -> Models:
    key = (t5_name, sqlcoder_id)
    if key in _MODELS:
        return _MODELS[key]

    t5 = load_t5(t5_name)
    sqlcoder = load_sqlcoder(sqlcoder_id)
    models = Models(
        t5_tok=t5[0] if t5 else None,
        t5_model=t5[1] if t5 else None,
        sqlcoder_tok=sqlcoder[0] if sqlcoder else None,
        sqlcoder_model=sqlcoder[1] if sqlcoder else None,
    )
    _MODELS[key] = models
    return models





# -------------------------
# Buckets we expose in UI
# -------------------------
BUCKETS = ["select", "from", "join_edges", "where", "group_by", "having", "order_by", "limit"]


# -------------------------
# Canonicalization helpers
# -------------------------
def _norm_ws(s: str) -> str:
    return " ".join((s or "").strip().split())

def _lower(s: str) -> str:
    return (s or "").lower()

def _stable_id(kind: str, text: str) -> str:
    h = hashlib.md5(f"{kind}|{text}".encode("utf-8")).hexdigest()[:10]
    return f"{kind[:2]}_{h}"


def _build_alias_map(ast: exp.Expression) -> Dict[str, str]:
    """
    alias -> real_table, lowercased.
    Also maps real_table -> real_table to simplify resolution.
    """
    alias_map: Dict[str, str] = {}
    for t in ast.find_all(exp.Table):
        real = _lower(t.name or "")
        if not real:
            continue
        alias = _lower((t.alias or "") or "")
        if alias:
            alias_map[alias] = real
        alias_map[real] = real
    return alias_map


def canonicalize_sql(sql: str, dialect: str = "sqlite") -> Tuple[exp.Expression, str]:
    """
    Parse SQL -> AST, then:
      - replace alias qualifiers in Column.table with real table name
      - drop table aliases in FROM/JOIN (optional, but helps stable rendering)
      - stable render
    Returns (ast, canon_sql)
    """
    ast = sqlglot.parse_one(sql, read=dialect)
    alias_map = _build_alias_map(ast)

    # Rewrite Column.table = alias -> real table
    for c in ast.find_all(exp.Column):
        if c.table:
            t = _lower(c.table)
            if t in alias_map:
                c.set("table", exp.to_identifier(alias_map[t]))

    # Drop table aliases for stable printing
    for t in ast.find_all(exp.Table):
        if t.alias:
            t.set("alias", None)

    canon = ast.sql(dialect=dialect, pretty=False)
    canon = _norm_ws(canon)
    return ast, canon


def _canon_identifier_expr(e: exp.Expression, dialect: str = "sqlite") -> str:
    """
    Stable string for expressions (SELECT items, GROUP BY cols, ORDER BY terms, WHERE/HAVING predicates).
    At this point aliases are already resolved via canonicalize_sql().
    """
    s = e.sql(dialect=dialect, pretty=False)
    return _lower(_norm_ws(s))


def _split_conjunction(expr: exp.Expression) -> List[exp.Expression]:
    """Split by AND only (safe and simple). OR stays as a single atom."""
    if isinstance(expr, exp.And):
        return _split_conjunction(expr.left) + _split_conjunction(expr.right)
    return [expr]


def _canon_commutative_pred(e: exp.Expression, dialect: str = "sqlite") -> str:
    """
    Canonicalize a predicate atom:
      - for EQ/NEQ, sort sides (a=b same as b=a)
      - otherwise stable-render lowercased
    """
    if isinstance(e, (exp.EQ, exp.NEQ)):
        left = _canon_identifier_expr(e.left, dialect)
        right = _canon_identifier_expr(e.right, dialect)
        a, b = sorted([left, right])
        op = "=" if isinstance(e, exp.EQ) else "!="
        return f"{a} {op} {b}"
    return _canon_identifier_expr(e, dialect)


# -------------------------
# JOIN edge extraction
# -------------------------
def _canon_join_edge(left_col: exp.Column, right_col: exp.Column, dialect: str = "sqlite") -> str:
    """
    Column inputs are already de-aliased at canonicalize_sql stage.
    Format: (table.col)=(table2.col) with commutative normalization.
    """
    l = _canon_identifier_expr(left_col, dialect)
    r = _canon_identifier_expr(right_col, dialect)
    a, b = sorted([l, r])
    return f"{a} = {b}"


def extract_join_edges(ast: exp.Expression, dialect: str = "sqlite") -> Set[str]:
    """
    Returns set of canonical join edges:
      - explicit JOIN ... ON ... (all equality predicates inside ON, including AND chains)
      - implicit joins: WHERE contains equality between qualified columns from different tables
    """
    edges: Set[str] = set()

    # A) Explicit JOIN ... ON ...
    for j in ast.find_all(exp.Join):
        on_expr = j.args.get("on")
        if not on_expr:
            continue
        for eq in on_expr.find_all(exp.EQ):
            if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                # require different tables
                if eq.left.table and eq.right.table and _lower(eq.left.table) != _lower(eq.right.table):
                    edges.add(_canon_join_edge(eq.left, eq.right, dialect))

    # B) Implicit join via WHERE equality between qualified columns
    where = ast.args.get("where")
    if where and where.this:
        for eq in where.find_all(exp.EQ):
            if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                if eq.left.table and eq.right.table and _lower(eq.left.table) != _lower(eq.right.table):
                    edges.add(_canon_join_edge(eq.left, eq.right, dialect))

    return edges


# -------------------------
# 1) Parse into clause buckets
# -------------------------
def parse_sql_into_buckets(sql: str, dialect: str = "sqlite") -> Tuple[str, Dict[str, Set[str]], Dict[str, List[str]]]:
    """
    Returns:
      canon_sql: stable SQL string (de-aliased, lower/space normalized)
      buckets: dict[bucket] -> set of atoms (strings)
    Buckets:
      select: set of select expressions (whole)
      from: set of base tables in FROM (table names only)
      join_edges: set of canonical join edges (t.c = t2.c)
      where: set of predicate atoms split by AND (OR remains single atom)
      group_by: set of group by expressions
      having: set of having predicate atoms split by AND (optional, we do AND-split)
      order_by: set of order by terms
      limit: set with limit value (as string) if present
    """
    ast, canon_sql = canonicalize_sql(sql, dialect=dialect)

    buckets: Dict[str, Set[str]] = {k: set() for k in BUCKETS}

    # SELECT
    select_exprs = ast.args.get("expressions") or []
    for e in select_exprs:
        buckets["select"].add(_canon_identifier_expr(e, dialect))

    # FROM (base tables only)
    # sqlglot represents FROM as exp.From with expressions; easiest robust approach:
    # FROM (prefer top-level)
    from_node = ast.args.get("from")
    if from_node and from_node.expressions:
        for f in from_node.expressions:
            if isinstance(f, exp.Table) and f.name:
                buckets["from"].add(_lower(f.name))
            else:
                buckets["from"].add(_canon_identifier_expr(f, dialect))

    # Fallback: if nothing captured, or to ensure we don't miss tables
    if not buckets["from"]:
        for t in ast.find_all(exp.Table):
            if t.name:
                buckets["from"].add(_lower(t.name))

    # JOIN EDGES (graph-like)
    buckets["join_edges"] = extract_join_edges(ast, dialect=dialect)

    # WHERE (AND-split)
    where = ast.args.get("where")
    if where and where.this:
        for cond in _split_conjunction(where.this):
            buckets["where"].add(_canon_commutative_pred(cond, dialect))

    # GROUP BY
    group = ast.args.get("group")
    if group and group.expressions:
        for g in group.expressions:
            buckets["group_by"].add(_canon_identifier_expr(g, dialect))

    # HAVING (AND-split)
    having = ast.args.get("having")
    if having and having.this:
        for cond in _split_conjunction(having.this):
            buckets["having"].add(_canon_commutative_pred(cond, dialect))

    # ORDER BY
    order = ast.args.get("order")
    if order and order.expressions:
        for o in order.expressions:
            buckets["order_by"].add(_canon_identifier_expr(o, dialect))

    # LIMIT
    limit = ast.args.get("limit")
    if limit and limit.this:
        buckets["limit"].add(_canon_identifier_expr(limit.this, dialect))
    
    clause_atoms = extract_clause_atoms(ast, dialect=dialect)

    return canon_sql, buckets, clause_atoms

CLAUSE_ORDER = ["select","from","join","where","group_by","having","order_by","limit"]

def build_best_clause_atoms(best_model: str,
                            clause_atoms_by_model: Dict[str, Dict[str, List[str]]],
                            atom_support: Dict[Tuple[str,str], Dict[str, Any]]) -> List[Dict[str, Any]]:
    models = list(clause_atoms_by_model.keys())
    others = [m for m in models if m != best_model]

    items: List[Dict[str, Any]] = []

    for bucket in CLAUSE_ORDER:
        best_list = clause_atoms_by_model[best_model].get(bucket, [])
        for atom_text in best_list:
            info = atom_support.get((bucket, atom_text), {"support": 1, "models": [best_model]})
            k = int(info.get("support", 1))

            alts = []
            seen_alts = set()
            for om in others:
                for alt_text in clause_atoms_by_model[om].get(bucket, []):
                    if alt_text == atom_text:
                        continue
                    if alt_text in seen_alts:
                        continue
                    seen_alts.add(alt_text)
                    alt_info = atom_support.get((bucket, alt_text), {"support": 1, "models": [om]})
                    alt_k = int(alt_info.get("support", 1))
                    alts.append({
                        "model": om,
                        "bucket": bucket,
                        "text": alt_text,
                        "support": alt_k,
                        "colorTier": color_tier(alt_k),
                    })

            alts.sort(key=lambda x: (-x["support"], x["model"], x["text"]))

            items.append({
                "id": _stable_id(bucket, atom_text),
                "bucket": bucket,
                "text": atom_text,            # already "(SELECT ...)" style
                "support": k,
                "colorTier": color_tier(k),
                "supportModels": info.get("models", []),
                "alternatives": alts,
                "isExtra": False,
            })

    return items

def build_extra_clause_atoms(best_model: str, clause_atoms_by_model: Dict[str, Dict[str, List[str]]], atom_support):
    models = list(clause_atoms_by_model.keys())
    others = [m for m in models if m != best_model]

    extras = []
    for bucket in CLAUSE_ORDER:
        best_set = set(clause_atoms_by_model[best_model].get(bucket, []))
        if best_set:
            continue
        other_set = set()
        for om in others:
            other_set |= set(clause_atoms_by_model[om].get(bucket, []))

        for atom_text in sorted(list(other_set - best_set)):
            info = atom_support.get((bucket, atom_text), {"support": 1, "models": []})
            k = int(info.get("support", 1))
            alts = []
            for om in others:
                if atom_text in clause_atoms_by_model[om].get(bucket, []):
                    alts.append({
                        "model": om,
                        "bucket": bucket,
                        "text": atom_text,
                        "support": k,
                        "colorTier": color_tier(k),
                    })
            extras.append({
                "id": _stable_id(bucket, atom_text),
                "bucket": bucket,
                "text": atom_text,
                "support": k,
                "colorTier": color_tier(k),
                "supportModels": info.get("models", []),
                "alternatives": alts,
                "isExtra": True,
            })
    return extras


def _clause_atom(bucket: str, content: str) -> str:
    # what shows in UI: (SELECT ...), (FROM ...), etc.
    content = _norm_ws(content)
    return f"({bucket.upper()} {content})"

def extract_clause_atoms(ast: exp.Expression, dialect: str = "sqlite") -> Dict[str, List[str]]:
    """
    Returns clause-atoms (strings with clause prefix).
    Each atom is a full clause fragment like:
      (SELECT a, b), (FROM t), (JOIN u ON ...), (WHERE ...), ...
    """
    out: Dict[str, List[str]] = {k: [] for k in ["select","from","join","where","group_by","having","order_by","limit"]}

    # SELECT (single atom = full select list)
    select_exprs = ast.args.get("expressions") or []
    if select_exprs:
        sel = ", ".join([_canon_identifier_expr(e, dialect) for e in select_exprs])
        out["select"].append(_clause_atom("select", sel))

    # FROM (single atom; keep only base tables if possible)
    # FROM (single atom; robust across sqlglot variants)
    from_node = ast.args.get("from")
    parts = []

    if from_node:
        # Case 1: sqlglot uses .this for the base FROM source
        if getattr(from_node, "this", None) is not None:
            f = from_node.this
            if isinstance(f, exp.Table) and f.name:
                parts.append(_lower(f.name))
            else:
                parts.append(_canon_identifier_expr(f, dialect))

        # Case 2: sqlglot uses .expressions for multiple FROM sources
        for f in (getattr(from_node, "expressions", None) or []):
            if isinstance(f, exp.Table) and f.name:
                parts.append(_lower(f.name))
            else:
                parts.append(_canon_identifier_expr(f, dialect))

    # Fallback: if still empty, derive base table from all tables excluding join targets
    if not parts:
        join_tables = set()
        for j in ast.find_all(exp.Join):
            if isinstance(j.this, exp.Table) and j.this.name:
                join_tables.add(_lower(j.this.name))

        for t in ast.find_all(exp.Table):
            if t.name and _lower(t.name) not in join_tables:
                parts.append(_lower(t.name))
                break

    if parts:
        out["from"].append(_clause_atom("from", ", ".join(dict.fromkeys(parts))))

    # JOIN (one atom per JOIN ... ON ...)
    for j in ast.find_all(exp.Join):
        tgt = j.this  # table/subquery
        tgt_str = _canon_identifier_expr(tgt, dialect) if tgt else ""
        on_expr = j.args.get("on")
        if on_expr:
            on_str = _canon_identifier_expr(on_expr, dialect)
            out["join"].append(_clause_atom("join", f"{tgt_str} ON {on_str}"))
        else:
            out["join"].append(_clause_atom("join", f"{tgt_str}"))

    # WHERE (single atom = full where expression)
    where = ast.args.get("where")
    if where and where.this:
        out["where"].append(_clause_atom("where", _canon_identifier_expr(where.this, dialect)))

    # GROUP BY (single atom)
    group = ast.args.get("group")
    if group and group.expressions:
        gb = ", ".join([_canon_identifier_expr(g, dialect) for g in group.expressions])
        out["group_by"].append(_clause_atom("group_by", gb))

    # HAVING (single atom)
    having = ast.args.get("having")
    if having and having.this:
        out["having"].append(_clause_atom("having", _canon_identifier_expr(having.this, dialect)))

    # ORDER BY (single atom)
    order = ast.args.get("order")
    if order and order.expressions:
        ob = ", ".join([_canon_identifier_expr(o, dialect) for o in order.expressions])
        out["order_by"].append(_clause_atom("order_by", ob))

    # LIMIT (single atom)
    limit = ast.args.get("limit")
    if limit and limit.this:
        out["limit"].append(_clause_atom("limit", _canon_identifier_expr(limit.this, dialect)))

    for key in out:
        out[key] = list(dict.fromkeys(out[key]))
    return out

# -------------------------
# 2) Agreement scoring (bucket-level)
# -------------------------
def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

@dataclass
class AgreementResult:
    canon_sql: Dict[str, str]
    buckets_by_model: Dict[str, Dict[str, Set[str]]]
    clause_atoms_by_model: Dict[str, Dict[str, List[str]]]
    atom_support: Dict[Tuple[str, str], Dict[str, Any]]
    clause_atom_support: Dict[Tuple[str, str], Dict[str, Any]]   # ADD
    model_bucket_sim: Dict[str, Dict[str, float]]
    model_total: Dict[str, float]


def compute_bucket_agreement(
    sqls: Dict[str, str],
    dialect: str = "sqlite",
    bucket_weights: Optional[Dict[str, float]] = None,
    support_points: Optional[Dict[int, float]] = None,
) -> AgreementResult:
    """
    Agreement combines:
      A) Support-based points for atoms shared across models (interpretable)
      B) Bucket Jaccard similarity bonus per model (especially useful for join_edges)

    Defaults:
      - support_points: {2:1.0, 3:2.0, ...}
      - bucket_weights: join_edges/having/where emphasized lightly
    """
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
    for m, sql in sqls.items():
        try:
            csql, buckets, clause_atoms = parse_sql_into_buckets(sql, dialect=dialect)
        except Exception as e:
            print(f"[agreement] Skipping unparseable SQL from {m}: {e}")
            failed_models.append(m)
            continue
        canon_sql[m] = csql
        buckets_by_model[m] = buckets
        clause_atoms_by_model[m] = clause_atoms

    if not buckets_by_model:
        raise RuntimeError(
            "No model produced parseable SQL. "
            + "; ".join(f"{m} failed to parse" for m in failed_models)
        )

    models = [m for m in sqls.keys() if m in buckets_by_model]

    # 2) Atom support across models (per bucket)
    support: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for m in models:
        for b in BUCKETS:
            for atom in buckets_by_model[m][b]:
                support[(b, atom)].append(m)

    atom_support: Dict[Tuple[str, str], Dict[str, Any]] = {
        k: {"support": len(ms), "models": sorted(ms)} for k, ms in support.items()
    }

    clause_support: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for m in models:
        for b in CLAUSE_ORDER:
            for atom in clause_atoms_by_model[m].get(b, []):
                clause_support[(b, atom)].append(m)

    clause_atom_support: Dict[Tuple[str, str], Dict[str, Any]] = {
        k: {"support": len(ms), "models": sorted(ms)} for k, ms in clause_support.items()
    }
    # 3) Support-based scoring (points for shared atoms)
    model_total = {m: 0.0 for m in models}
    for (b, atom), info in atom_support.items():
        k = info["support"]
        if k < 2:
            continue
        pts = float(support_points.get(k, 0.0))
        # weight by bucket
        pts *= float(bucket_weights.get(b, 1.0))
        for m in info["models"]:
            model_total[m] += pts

    # 4) Bucket-level Jaccard bonus (avg similarity to others per bucket)
    model_bucket_sim: Dict[str, Dict[str, float]] = {m: {} for m in models}
    for m in models:
        for b in BUCKETS:
            sims = []
            for m2 in models:
                if m2 == m:
                    continue
                sims.append(jaccard(buckets_by_model[m][b], buckets_by_model[m2][b]))
            avg_sim = sum(sims) / max(len(sims), 1)
            model_bucket_sim[m][b] = avg_sim
            # add as bonus, lightly weighted
            model_total[m] += 0.5 * float(bucket_weights.get(b, 1.0)) * avg_sim

    return AgreementResult(
        canon_sql=canon_sql,
        buckets_by_model=buckets_by_model,
        clause_atoms_by_model=clause_atoms_by_model,
        atom_support=atom_support,
        clause_atom_support=clause_atom_support,   # ADD
        model_bucket_sim=model_bucket_sim,
        model_total=model_total,
    )


# -------------------------
# 3) Best model + UI atoms + extra atoms
# -------------------------
def pick_best_model(model_total: Dict[str, float]) -> str:
    # stable tie-break preference (keep your same ordering)
    pref = {"Ollama": 0, "T5SQL": 1, "SQLCoder": 2}
    return sorted(model_total.keys(), key=lambda m: (-model_total[m], pref.get(m, 99)))[0]

def color_tier(support: int) -> str:
    if support >= 3:
        return "high"
    if support == 2:
        return "med"
    return "low"

def build_best_and_extra_atoms(
    best_model: str,
    buckets_by_model: Dict[str, Dict[str, Set[str]]],
    atom_support: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Returns:
      best_atoms: atoms in best_model with alternatives from others (same bucket)
      extra_atoms: atoms missing in best_model but present in others
    """
    models = list(buckets_by_model.keys())
    others = [m for m in models if m != best_model]

    best_atoms: List[Dict[str, Any]] = []
    extra_atoms: List[Dict[str, Any]] = []

    for b in BUCKETS:
        best_vals = sorted(list(buckets_by_model[best_model][b]))
        other_union: Set[str] = set()
        for om in others:
            other_union |= set(buckets_by_model[om][b])

        # Build best atoms with alternatives
        for atom in best_vals:
            info = atom_support.get((b, atom), {"support": 1, "models": [best_model]})
            k = int(info.get("support", 1))

            alts = []
            for om in others:
                for alt_atom in sorted(list(buckets_by_model[om][b])):
                    alt_info = atom_support.get((b, alt_atom), {"support": 1, "models": [om]})
                    alt_k = int(alt_info.get("support", 1))
                    alts.append({
                        "model": om,
                        "bucket": b,
                        "text": alt_atom,
                        "support": alt_k,
                        "colorTier": color_tier(alt_k),
                    })

            # rank alternatives: high support first
            alts.sort(key=lambda x: (-x["support"], x["model"], x["text"]))

            best_atoms.append({
                "id": _stable_id(b, atom),
                "bucket": b,
                "text": atom,
                "support": k,
                "colorTier": color_tier(k),
                "supportModels": info.get("models", []),
                "alternatives": alts,
                "isExtra": False,
            })

        # Build extra atoms (present in others, missing in best)
        missing = sorted(list(other_union - set(best_vals)))
        for atom in missing:
            info = atom_support.get((b, atom), {"support": 1, "models": []})
            k = int(info.get("support", 1))
            support_models = [canonical_model_name(m) for m in info.get("models", [])]
            extra_atoms.append({
                "id": _stable_id(b, atom),
                "bucket": b,
                "text": atom,
                "support": k,
                "colorTier": color_tier(k),
                "supportModels": support_models,
                "sourceModel": support_models[0] if len(support_models) == 1 else None,
                "isExtra": True,
            })

    # UI-friendly ordering: show ORDER/LIMIT/HAVING/WHERE early
    priority = {"order_by": 0, "limit": 1, "having": 2, "where": 3, "join_edges": 4, "group_by": 5, "from": 6, "select": 7}
    best_atoms.sort(key=lambda x: (priority.get(x["bucket"], 99), -x["support"], x["text"]))
    extra_atoms.sort(key=lambda x: (priority.get(x["bucket"], 99), -x["support"], x["text"]))

    return best_atoms, extra_atoms

    print(f"\n=== {name} ===")
    print(f"shape = {len(mat)} x {len(col_labels)}")

    if not mat:
        print("(empty)")
        return

    # Header
    print("rows (NL atoms):")
    for i, r in enumerate(row_labels):
        print(f"  {i}: {r}")

    print("cols (SQL atoms):")
    for j, c in enumerate(col_labels):
        print(f"  {j}: {c}")

    print("\nvalues:")
    for i, row in enumerate(mat):
        vals = ", ".join(f"{x:.{decimals}f}" for x in row)
        print(f"{i} [{row_labels[i]}] -> [{vals}]")


def _tree_node(label: str, node_type: str, children: Optional[List[Dict[str, Any]]] = None, highlight: bool = False) -> Dict[str, Any]:
    return {
        "label": label,
        "type": node_type,
        "highlight": highlight,
        "children": children or [],
    }


def build_sql_tree(best_sql: str, highlighted_atoms: Optional[Set[str]] = None) -> Dict[str, Any]:
    highlighted_atoms = highlighted_atoms or set()
    try:
        ast = sqlglot.parse_one(best_sql, read="sqlite")
    except Exception:
        return _tree_node(best_sql, "sql")

    children: List[Dict[str, Any]] = []

    from_node = ast.args.get("from")
    if from_node:
        sources = []
        if getattr(from_node, "this", None) is not None:
            sources.append(_canon_identifier_expr(from_node.this))
        for expr_node in getattr(from_node, "expressions", None) or []:
            sources.append(_canon_identifier_expr(expr_node))
        if sources:
            atom = _clause_atom("from", ", ".join(dict.fromkeys(sources)))
            children.append(_tree_node(atom, "from", highlight=atom in highlighted_atoms))

    join_nodes = []
    for join in ast.find_all(exp.Join):
        target = _canon_identifier_expr(join.this) if join.this else ""
        on_expr = join.args.get("on")
        atom = _clause_atom("join", f"{target} ON {_canon_identifier_expr(on_expr)}" if on_expr else target)
        join_nodes.append(_tree_node(atom, "join", highlight=atom in highlighted_atoms))
    if join_nodes:
        children.append(_tree_node("JOIN", "group", join_nodes))

    select_exprs = ast.args.get("expressions") or []
    if select_exprs:
        atom = _clause_atom("select", ", ".join(_canon_identifier_expr(expr_node) for expr_node in select_exprs))
        children.append(_tree_node(atom, "select", highlight=atom in highlighted_atoms))

    group = ast.args.get("group")
    if group and group.expressions:
        atom = _clause_atom("group_by", ", ".join(_canon_identifier_expr(expr_node) for expr_node in group.expressions))
        children.append(_tree_node(atom, "group_by", highlight=atom in highlighted_atoms))

    having = ast.args.get("having")
    if having and having.this:
        atom = _clause_atom("having", _canon_identifier_expr(having.this))
        children.append(_tree_node(atom, "having", highlight=atom in highlighted_atoms))

    where = ast.args.get("where")
    if where and where.this:
        atom = _clause_atom("where", _canon_identifier_expr(where.this))
        children.append(_tree_node(atom, "where", highlight=atom in highlighted_atoms))

    order = ast.args.get("order")
    if order and order.expressions:
        atom = _clause_atom("order_by", ", ".join(_canon_identifier_expr(expr_node) for expr_node in order.expressions))
        children.append(_tree_node(atom, "order_by", highlight=atom in highlighted_atoms))

    limit = ast.args.get("limit")
    if limit and limit.this:
        atom = _clause_atom("limit", _canon_identifier_expr(limit.this))
        children.append(_tree_node(atom, "limit", highlight=atom in highlighted_atoms))

    return _tree_node("SQL Tree", "root", children)


def normalize_model_prefs(model_pref: Dict[str, float], models: List[str]) -> Dict[str, float]:
    prior = 1.0
    values = [prior + max(0.0, model_pref.get(m, 0.0)) for m in models]
    total = sum(values)
    if total <= 1e-12:
        even = 1.0 / max(len(models), 1)
        return {m: even for m in models}
    return {m: (prior + max(0.0, model_pref.get(m, 0.0))) / total for m in models}


def print_matrix(name: str, row_labels: List[str], col_labels: List[str], matrix: Any):
    print(f"\n{name}:")
    if not row_labels or not col_labels:
        print("  (empty)")
        return
    header = "  " + " | ".join(f"{c[:16]:>16}" for c in col_labels)
    print(header)
    for i, row in enumerate(row_labels):
        vals = []
        for j in range(len(col_labels)):
            if isinstance(matrix, dict):
                v = matrix.get((i, j), 0.0)
            else:
                v = matrix[i][j] if i < len(matrix) and j < len(matrix[i]) else 0.0
            vals.append(f"{float(v):16.3f}")
        print(f"  {row[:24]:<24} | {' | '.join(vals)}")


def _sql_parses(sql: str, dialect: str = "sqlite") -> bool:
    if not sql:
        return False
    try:
        sqlglot.parse_one(sql, read=dialect)
        return True
    except Exception:
        return False


def _salvage_sql(text: str) -> str:
    """Recover SQL from models that emit Python-style concatenated strings.

    Small instruct models sometimes answer with artifacts like:
        SELECT ... FROM Student AS S "
            "JOIN Has_Pet ...
        )
    Collapse the quote/newline junctions, strip leftover double quotes, and
    drop trailing unmatched closing parens. Returns "" if nothing parses.
    """
    t = re.sub(r'"\s*\n\s*"', " ", text or "")  # " \n " junctions
    t = t.replace('"', "")  # remaining artifact quotes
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
    # Prefer the first SELECT/WITH... statement if present.
    match = re.search(r"(?is)\b((?:with|select)\b.+?)(?:;?\s*$)", raw)
    if match:
        candidate = match.group(1).strip().rstrip(";")
    else:
        candidate = raw.split("\n\n")[0].strip().rstrip(";")
    if _sql_parses(candidate):
        return candidate
    salvaged = _salvage_sql(raw)
    return salvaged or candidate


def generate_three_sqls(
    question: str,
    schema_json: Dict[str, Any],
    enable_ollama: bool = True,
    enable_t5: bool = True,
    enable_sqlcoder: bool = True,
    beta: float = BETA,
    lambda_model_pref: float = LAMBDA_MODEL_PREF,
) -> Dict[str, Any]:
    ollama_model = DEFAULT_OLLAMA_MODEL
    t5_model_name = DEFAULT_T5
    sqlcoder_id = DEFAULT_SQLCODER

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

    # Prefer Ollama first so the demo stays responsive when HF models are missing.
    if enable_ollama:
        try:
            ollama_prompt = build_ollama_prompt(question, schema_str)
            print("\n=== Ollama Prompt ===", ollama_prompt)
            print(f"[run] Using Ollama model: {ollama_model}")
            ollama_sql = extract_sql(call_ollama(ollama_prompt, model_name=ollama_model))
            print("=== Ollama SQL ===", ollama_sql)
            sqls["Llama 3.1"] = ollama_sql
        except Exception as e:
            errors["Llama 3.1"] = str(e)
            print(f"[run] Ollama failed: {e}")

    if enable_t5:
        t5 = load_t5(t5_model_name)
        if t5 is not None:
            try:
                t5_tok, t5_model = t5
                prompt = t5_prompt(question, schema_str)
                inputs = t5_tok(prompt, return_tensors="pt", truncation=True).to(DEVICE)
                print("\n=== T5 Prompt ===", prompt)
                with torch.inference_mode():
                    out = t5_model.generate(**inputs, max_new_tokens=128, num_beams=1, do_sample=False)
                t5_sql = extract_sql(t5_tok.decode(out[0], skip_special_tokens=True))
                print("=== T5 SQL ===", t5_sql)
                sqls["T5SQL"] = t5_sql
            except Exception as e:
                errors["T5SQL"] = str(e)
                print(f"[run] T5 failed: {e}")
        else:
            errors["T5SQL"] = "model failed to load"

    if enable_sqlcoder:
        sqlcoder = load_sqlcoder(sqlcoder_id)
        if sqlcoder is not None:
            try:
                sqlcoder_tok, sqlcoder_model = sqlcoder
                sqlcoder_sql = extract_sql(call_sqlcoder(question, schema_ddl, sqlcoder_tok, sqlcoder_model))
                print("\n=== SQLCoder SQL ===", sqlcoder_sql)
                sqls["SQLCoder"] = sqlcoder_sql
            except Exception as e:
                errors["SQLCoder"] = str(e)
                print(f"[run] SQLCoder failed: {e}")
        else:
            errors["SQLCoder"] = "model unavailable (CUDA/bitsandbytes required)"

    if not sqls:
        raise RuntimeError(
            "No model produced SQL. "
            + "; ".join(f"{k}: {v}" for k, v in errors.items())
        )

    # ---- Agreement scoring (uses your existing extractor) ----
    agree = compute_bucket_agreement(sqls, dialect="sqlite")
    # Drop models whose SQL could not be parsed into atoms so downstream
    # scoring/selection only sees models that participated in agreement.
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

    U = build_U(
        nl_atoms=nl_atoms,
        sql_atoms=sql_atom_vocab,
        M=M,
        store=store,
    )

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

    # ---- Debug print for matrices ----
    print("\n================ MATRIX DEBUG ================")
    print("Question:", question)

    print("\nNL atoms:")
    for i, x in enumerate(nl_atoms):
        print(f"  {i}: {x}")

    print("\nSQL atom vocab:")
    for j, a in enumerate(sql_atom_vocab):
        print(f"  {j}: {a}")

    print_matrix("M_raw", nl_atoms, sql_atom_vocab, M_raw)
    print_matrix("M", nl_atoms, sql_atom_vocab, M)
    print_matrix("U", nl_atoms, sql_atom_vocab, U)
    print_matrix("P", nl_atoms, sql_atom_vocab, P)
    print_matrix("C", nl_atoms, sql_atom_vocab, C)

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
    best_canon_sql = agree.canon_sql[best_model]
   

    best_atoms = build_best_clause_atoms(
        best_model=best_model,
        clause_atoms_by_model=agree.clause_atoms_by_model,
        atom_support=agree.clause_atom_support,   # you must store this in AgreementResult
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

    highlighted_atoms = {atom["text"] for atom in best_atoms}
    sql_tree = build_sql_tree(best_sql, highlighted_atoms=highlighted_atoms)
    normalized_model_pref = normalize_model_prefs(store.model_pref, list(sqls.keys()))

    
    return {
        "sqls": sqls,
        "selected_models": selected_models,
        "available_models": AVAILABLE_MODELS,
        "best_model": best_model,
        "best_sql": best_sql,
        "best_canon_sql": best_canon_sql,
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
        "model_pref_normalized": normalized_model_pref,

        # scoring / explainability
        "model_total": agree.model_total,
        "model_bucket_sim": agree.model_bucket_sim,  # shows JOIN similarity etc.

        # debug (full buckets)
        "canon_sql": agree.canon_sql,
        "buckets_by_model": {
            m: {b: sorted(list(agree.buckets_by_model[m][b])) for b in BUCKETS}
            for m in sqls.keys()
        },

        # UI payload
        "best_atoms": best_atoms,
        "extra_atoms": extra_atoms,
        "sql_tree": sql_tree,
        "M_raw": M_raw,
        "C": C,
        "nl_items": ui_alignment["nl_items"],
        "sql_items": ui_alignment["sql_items"],
    }
