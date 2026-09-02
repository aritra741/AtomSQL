"""Flask entry point for the AtomSQL VLDB demo."""

from __future__ import annotations

import json
import logging
import os

from flask import Flask, jsonify, request, send_from_directory

from atomsql import (
    generate_three_sqls,
    load_memory_store,
    save_memory_store,
    update_H_with_click,
    update_model_pref,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
TABLES_JSON_PATH = os.path.join(ROOT, "data", "tables.json")

app = Flask(__name__, static_folder="static")
_SCHEMA_BY_ID = None


def _load_schemas():
    global _SCHEMA_BY_ID
    if _SCHEMA_BY_ID is None:
        with open(TABLES_JSON_PATH, "r", encoding="utf-8") as f:
            tables = json.load(f)
        _SCHEMA_BY_ID = {item["db_id"]: item for item in tables}
    return _SCHEMA_BY_ID


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/schemas")
def list_schemas():
    schemas = [{"db_id": db_id} for db_id in sorted(_load_schemas().keys())]
    return jsonify({"schemas": schemas})


@app.get("/api/schema/<db_id>")
def get_schema(db_id):
    schema = _load_schemas().get(db_id)
    if schema is None:
        return jsonify({"error": f"schema not found: {db_id}"}), 404
    return jsonify({"schema": schema})


@app.post("/api/run")
def run():
    data = request.get_json(force=True) or {}
    question = data.get("question", "")
    schema_json = data.get("schema_json", {})
    try:
        result = generate_three_sqls(
            question,
            schema_json,
            enabled_models=data.get("enabled_models"),
            enable_ollama=bool(data.get("enable_ollama", True)),
            enable_openai=bool(data.get("enable_openai", True)),
            enable_anthropic=bool(data.get("enable_anthropic", True)),
            enable_gemini=bool(data.get("enable_gemini", False)),
            beta=float(data.get("beta", 0.0)),
            lambda_model_pref=float(data.get("lambda_model_pref", 0.15)),
        )
    except Exception as exc:
        logging.getLogger("atomsql").exception("Run failed")
        return jsonify({"error": str(exc)}), 500
    return jsonify({"sqls": result})


@app.post("/api/click")
def click():
    data = request.get_json(force=True) or {}
    nl_atom = data.get("nl_atom")
    sql_atom = data.get("sql_atom")
    model_name = data.get("model_name")
    if not nl_atom or not sql_atom or not model_name:
        return jsonify({"error": "nl_atom, sql_atom, and model_name are required"}), 400

    store = load_memory_store()
    update_H_with_click(store, nl_atom, sql_atom, boost=1.0)
    update_model_pref(store, model_name, delta=0.05)
    save_memory_store(store)
    return jsonify({
        "ok": True,
        "model_pref": store.model_pref,
        "num_memory_rows": len(store.rows),
    })


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host = os.environ.get("ATOMSQL_HOST", "0.0.0.0")
    port = int(os.environ.get("ATOMSQL_PORT", "8501"))
    print(f"AtomSQL demo: http://127.0.0.1:{port}")
    app.run(host=host, port=port, debug=False, use_reloader=False)
