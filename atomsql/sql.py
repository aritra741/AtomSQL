"""SQL canonicalization, clause-atom extraction, and SQL-tree construction."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp

from atomsql.config import BUCKETS


def norm_ws(s: str) -> str:
    return " ".join((s or "").strip().split())


def lower(s: str) -> str:
    return (s or "").lower()


def stable_id(kind: str, text: str) -> str:
    digest = hashlib.md5(f"{kind}|{text}".encode("utf-8")).hexdigest()[:10]
    return f"{kind[:2]}_{digest}"


def clause_atom(bucket: str, content: str) -> str:
    return f"({bucket.upper()} {norm_ws(content)})"


def limit_value(limit: Optional[exp.Expression], dialect: str = "sqlite") -> Optional[str]:
    """sqlglot 25+ stores the count on Limit.expression; older builds used .this."""
    if not limit:
        return None
    node = limit.this or limit.args.get("expression")
    if node is None:
        return None
    return canon_identifier_expr(node, dialect)


def _build_alias_map(ast: exp.Expression) -> Dict[str, str]:
    alias_map: Dict[str, str] = {}
    for table in ast.find_all(exp.Table):
        real = lower(table.name or "")
        if not real:
            continue
        alias = lower((table.alias or "") or "")
        if alias:
            alias_map[alias] = real
        alias_map[real] = real
    return alias_map


def canonicalize_sql(sql: str, dialect: str = "sqlite") -> Tuple[exp.Expression, str]:
    """Parse SQL, replace aliases with real tables, and return a stable rendering."""
    ast = sqlglot.parse_one(sql, read=dialect)
    alias_map = _build_alias_map(ast)

    for col in ast.find_all(exp.Column):
        if col.table:
            table = lower(col.table)
            if table in alias_map:
                col.set("table", exp.to_identifier(alias_map[table]))

    for table in ast.find_all(exp.Table):
        if table.alias:
            table.set("alias", None)

    canon = norm_ws(ast.sql(dialect=dialect, pretty=False))
    return ast, canon


def canon_identifier_expr(expr: exp.Expression, dialect: str = "sqlite") -> str:
    return lower(norm_ws(expr.sql(dialect=dialect, pretty=False)))


def split_conjunction(expr: exp.Expression) -> List[exp.Expression]:
    """Split by AND only. OR stays as a single atom."""
    if isinstance(expr, exp.And):
        return split_conjunction(expr.left) + split_conjunction(expr.right)
    return [expr]


def canon_commutative_pred(expr: exp.Expression, dialect: str = "sqlite") -> str:
    if isinstance(expr, (exp.EQ, exp.NEQ)):
        left = canon_identifier_expr(expr.left, dialect)
        right = canon_identifier_expr(expr.right, dialect)
        a, b = sorted([left, right])
        op = "=" if isinstance(expr, exp.EQ) else "!="
        return f"{a} {op} {b}"
    return canon_identifier_expr(expr, dialect)


def _canon_join_edge(left_col: exp.Column, right_col: exp.Column, dialect: str = "sqlite") -> str:
    a, b = sorted([canon_identifier_expr(left_col, dialect), canon_identifier_expr(right_col, dialect)])
    return f"{a} = {b}"


def extract_join_edges(ast: exp.Expression, dialect: str = "sqlite") -> Set[str]:
    """Equality join edges from JOIN ON and implicit WHERE equalities."""
    edges: Set[str] = set()

    for join in ast.find_all(exp.Join):
        on_expr = join.args.get("on")
        if not on_expr:
            continue
        for eq in on_expr.find_all(exp.EQ):
            if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                if eq.left.table and eq.right.table and lower(eq.left.table) != lower(eq.right.table):
                    edges.add(_canon_join_edge(eq.left, eq.right, dialect))

    where = ast.args.get("where")
    if where and where.this:
        for eq in where.find_all(exp.EQ):
            if isinstance(eq.left, exp.Column) and isinstance(eq.right, exp.Column):
                if eq.left.table and eq.right.table and lower(eq.left.table) != lower(eq.right.table):
                    edges.add(_canon_join_edge(eq.left, eq.right, dialect))

    return edges


def extract_clause_atoms(ast: exp.Expression, dialect: str = "sqlite") -> Dict[str, List[str]]:
    """Clause-level atoms such as (SELECT a, b) and (JOIN u ON ...)."""
    out: Dict[str, List[str]] = {
        k: [] for k in ["select", "from", "join", "where", "group_by", "having", "order_by", "limit"]
    }

    select_exprs = ast.args.get("expressions") or []
    if select_exprs:
        sel = ", ".join([canon_identifier_expr(e, dialect) for e in select_exprs])
        out["select"].append(clause_atom("select", sel))

    from_node = ast.args.get("from")
    parts: List[str] = []
    if from_node:
        if getattr(from_node, "this", None) is not None:
            source = from_node.this
            if isinstance(source, exp.Table) and source.name:
                parts.append(lower(source.name))
            else:
                parts.append(canon_identifier_expr(source, dialect))
        for source in getattr(from_node, "expressions", None) or []:
            if isinstance(source, exp.Table) and source.name:
                parts.append(lower(source.name))
            else:
                parts.append(canon_identifier_expr(source, dialect))

    if not parts:
        join_tables = set()
        for join in ast.find_all(exp.Join):
            if isinstance(join.this, exp.Table) and join.this.name:
                join_tables.add(lower(join.this.name))
        for table in ast.find_all(exp.Table):
            if table.name and lower(table.name) not in join_tables:
                parts.append(lower(table.name))
                break

    if parts:
        out["from"].append(clause_atom("from", ", ".join(dict.fromkeys(parts))))

    for join in ast.find_all(exp.Join):
        target = canon_identifier_expr(join.this, dialect) if join.this else ""
        on_expr = join.args.get("on")
        if on_expr:
            out["join"].append(clause_atom("join", f"{target} ON {canon_identifier_expr(on_expr, dialect)}"))
        else:
            out["join"].append(clause_atom("join", target))

    where = ast.args.get("where")
    if where and where.this:
        out["where"].append(clause_atom("where", canon_identifier_expr(where.this, dialect)))

    group = ast.args.get("group")
    if group and group.expressions:
        gb = ", ".join([canon_identifier_expr(g, dialect) for g in group.expressions])
        out["group_by"].append(clause_atom("group_by", gb))

    having = ast.args.get("having")
    if having and having.this:
        out["having"].append(clause_atom("having", canon_identifier_expr(having.this, dialect)))

    order = ast.args.get("order")
    if order and order.expressions:
        ob = ", ".join([canon_identifier_expr(o, dialect) for o in order.expressions])
        out["order_by"].append(clause_atom("order_by", ob))

    value = limit_value(ast.args.get("limit"), dialect)
    if value:
        out["limit"].append(clause_atom("limit", value))

    for key in out:
        out[key] = list(dict.fromkeys(out[key]))
    return out


def parse_sql_into_buckets(
    sql: str,
    dialect: str = "sqlite",
) -> Tuple[str, Dict[str, Set[str]], Dict[str, List[str]]]:
    ast, canon_sql = canonicalize_sql(sql, dialect=dialect)
    buckets: Dict[str, Set[str]] = {k: set() for k in BUCKETS}

    for expr in ast.args.get("expressions") or []:
        buckets["select"].add(canon_identifier_expr(expr, dialect))

    from_node = ast.args.get("from")
    if from_node and from_node.expressions:
        for source in from_node.expressions:
            if isinstance(source, exp.Table) and source.name:
                buckets["from"].add(lower(source.name))
            else:
                buckets["from"].add(canon_identifier_expr(source, dialect))

    if not buckets["from"]:
        for table in ast.find_all(exp.Table):
            if table.name:
                buckets["from"].add(lower(table.name))

    buckets["join_edges"] = extract_join_edges(ast, dialect=dialect)

    where = ast.args.get("where")
    if where and where.this:
        for cond in split_conjunction(where.this):
            buckets["where"].add(canon_commutative_pred(cond, dialect))

    group = ast.args.get("group")
    if group and group.expressions:
        for expr in group.expressions:
            buckets["group_by"].add(canon_identifier_expr(expr, dialect))

    having = ast.args.get("having")
    if having and having.this:
        for cond in split_conjunction(having.this):
            buckets["having"].add(canon_commutative_pred(cond, dialect))

    order = ast.args.get("order")
    if order and order.expressions:
        for expr in order.expressions:
            buckets["order_by"].add(canon_identifier_expr(expr, dialect))

    value = limit_value(ast.args.get("limit"), dialect)
    if value:
        buckets["limit"].add(value)

    return canon_sql, buckets, extract_clause_atoms(ast, dialect=dialect)


def _tree_node(
    label: str,
    node_type: str,
    children: Optional[List[Dict[str, Any]]] = None,
    highlight: bool = False,
) -> Dict[str, Any]:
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
            sources.append(canon_identifier_expr(from_node.this))
        for expr_node in getattr(from_node, "expressions", None) or []:
            sources.append(canon_identifier_expr(expr_node))
        if sources:
            atom = clause_atom("from", ", ".join(dict.fromkeys(sources)))
            children.append(_tree_node(atom, "from", highlight=atom in highlighted_atoms))

    join_nodes = []
    for join in ast.find_all(exp.Join):
        target = canon_identifier_expr(join.this) if join.this else ""
        on_expr = join.args.get("on")
        atom = clause_atom("join", f"{target} ON {canon_identifier_expr(on_expr)}" if on_expr else target)
        join_nodes.append(_tree_node(atom, "join", highlight=atom in highlighted_atoms))
    if join_nodes:
        children.append(_tree_node("JOIN", "group", join_nodes))

    select_exprs = ast.args.get("expressions") or []
    if select_exprs:
        atom = clause_atom("select", ", ".join(canon_identifier_expr(expr_node) for expr_node in select_exprs))
        children.append(_tree_node(atom, "select", highlight=atom in highlighted_atoms))

    group = ast.args.get("group")
    if group and group.expressions:
        atom = clause_atom("group_by", ", ".join(canon_identifier_expr(expr_node) for expr_node in group.expressions))
        children.append(_tree_node(atom, "group_by", highlight=atom in highlighted_atoms))

    having = ast.args.get("having")
    if having and having.this:
        atom = clause_atom("having", canon_identifier_expr(having.this))
        children.append(_tree_node(atom, "having", highlight=atom in highlighted_atoms))

    where = ast.args.get("where")
    if where and where.this:
        atom = clause_atom("where", canon_identifier_expr(where.this))
        children.append(_tree_node(atom, "where", highlight=atom in highlighted_atoms))

    order = ast.args.get("order")
    if order and order.expressions:
        atom = clause_atom("order_by", ", ".join(canon_identifier_expr(expr_node) for expr_node in order.expressions))
        children.append(_tree_node(atom, "order_by", highlight=atom in highlighted_atoms))

    value = limit_value(ast.args.get("limit"))
    if value:
        atom = clause_atom("limit", value)
        children.append(_tree_node(atom, "limit", highlight=atom in highlighted_atoms))

    return _tree_node("SQL Tree", "root", children)
