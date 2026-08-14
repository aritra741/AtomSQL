"""NL atom extraction and NL↔SQL alignment matrices (M, U, P, C)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from atomsql.config import BETA, CLAUSE_ORDER, NUMBER_WORDS, TOPK_MEMORY
from atomsql.memory import MemoryStore
from atomsql.schema import build_schema_concept_map, singularize_token


def tokenize_soft(s: str) -> Set[str]:
    s = s.lower()
    for ch in "()[],=<>._'\"":
        s = s.replace(ch, " ")
    return {tok for tok in s.split() if tok}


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
    for bucket in CLAUSE_ORDER:
        if sql_atom.startswith(f"({bucket.upper()} "):
            return bucket
    return None


def extract_atom_body(sql_atom: str) -> str:
    bucket = infer_bucket_from_clause_atom(sql_atom)
    if not bucket:
        return sql_atom.lower()
    prefix = f"({bucket.upper()} "
    if sql_atom.startswith(prefix) and sql_atom.endswith(")"):
        return sql_atom[len(prefix):-1].strip().lower()
    return sql_atom.lower()


def extract_nl_atoms(question: str) -> List[str]:
    """Phrase-level NL atoms so alignment runs over semantic chunks."""
    q = " ".join(question.lower().strip().split())
    if not q:
        return []

    atoms: List[str] = []
    seen: Set[str] = set()
    covered_tokens: Set[str] = set()

    def push(text: str) -> None:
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
    for pattern in phrase_patterns:
        for match in re.finditer(pattern, q):
            push(match.group(0))

    stopwords = {
        "a", "an", "the", "and", "or", "of", "for", "to", "with",
        "that", "which", "is", "are", "was", "were", "be", "find", "list", "get",
        "give", "me", "all", "please",
    }
    phrase_covered_ranges = []
    for pattern in phrase_patterns:
        phrase_covered_ranges.extend((m.start(), m.end()) for m in re.finditer(pattern, q))

    def in_phrase_range(start: int) -> bool:
        return any(a <= start < b for a, b in phrase_covered_ranges)

    for match in re.finditer(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+", q):
        token = match.group(0)
        if token in stopwords or token in covered_tokens:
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

    nums = [n for n in (normalize_number_token(tok) for tok in nl_tokens) if n is not None]
    has_num = bool(nums)
    quantified_phrase = has_num and len([tok for tok in nl_tokens if normalize_number_token(tok) is None]) > 0

    if bucket == "limit":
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
    """Build raw and row-normalized NL↔SQL alignment matrices."""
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
            raw_row.append(candidate_score * (support / max(num_models, 1)))
            candidates_for_nl.append(sql_atom)

        row_sum = sum(raw_row)
        M_raw.append(raw_row)
        M.append([x / row_sum for x in raw_row] if row_sum > 0 else [0.0] * len(sql_atoms))
        candidate_map[nl] = candidates_for_nl

    return M_raw, M, candidate_map


def similarity_nl_atoms(a: str, b: str) -> float:
    return 1.0 if a == b else 0.0


def build_U(
    nl_atoms: List[str],
    sql_atoms: List[str],
    M: List[List[float]],
    store: MemoryStore,
    topk: int = TOPK_MEMORY,
) -> List[List[float]]:
    """Historical preference matrix, falling back to M when memory is empty."""
    U = []
    for i, nl in enumerate(nl_atoms):
        scored_rows = [(similarity_nl_atoms(nl, r.nl_atom), r) for r in store.rows]
        scored_rows = [(sim, r) for sim, r in scored_rows if sim > 0]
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
        nums = [M[i][j] * (max(U[i][j], 1e-8) ** beta) for j in range(len(M[i]))]
        z = sum(nums)
        P.append(M[i][:] if z <= 1e-12 else [x / z for x in nums])
    return P


def build_confidence_matrix(M_raw: List[List[float]], P: List[List[float]]) -> List[List[float]]:
    return [[M_raw[i][j] * P[i][j] for j in range(len(M_raw[i]))] for i in range(len(M_raw))]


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
    """Hover-friendly NL↔SQL links used by the demo UI."""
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
        candidate_pairs: List[Tuple[float, float, int, int]] = []
        for i in range(n):
            for j in preferred_indices:
                sem = semantic_scores[(i, j)]
                hyb = hybrid_scores[(i, j)]
                if sem <= 0.0 or hyb < 0.55:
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
        linked = [
            {"sql_index": j, "sql_atom": sql_atom, "confidence": C[i][j]}
            for j, sql_atom in enumerate(sql_atoms)
            if C[i][j] > min_link_conf
        ]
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
        linked = [
            {"nl_index": i, "nl_atom": nl_atom, "confidence": C[i][j]}
            for i, nl_atom in enumerate(nl_atoms)
            if C[i][j] > min_link_conf
        ]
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

    return {"nl_items": nl_items, "sql_items": sql_items}
