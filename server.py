import json
import os

from flask import Flask, request, jsonify, send_from_directory
from backend import (
    generate_three_sqls,
    load_memory_store,
    save_memory_store,
    update_H_with_click,
    update_model_pref,
)

app = Flask(__name__, static_folder="static")

TABLES_JSON_PATH = os.path.join(os.path.dirname(__file__), "tables.json")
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
    return send_from_directory("static", "index.html")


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
            enable_ollama=bool(data.get("enable_ollama", True)),
            enable_t5=bool(data.get("enable_t5", False)),
            enable_sqlcoder=bool(data.get("enable_sqlcoder", False)),
            beta=float(data.get("beta", 0.0)),
            lambda_model_pref=float(data.get("lambda_model_pref", 0.15)),
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"sqls": result})


@app.post("/api/click")
def click():
    data = request.get_json(force=True) or {}
    nl_atom = data.get("nl_atom")
    sql_atom = data.get("sql_atom")
    model_name = data.get("model_name")
    nl_index = data.get("nl_index")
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
    app.run(host="0.0.0.0", port=8501, debug=False, use_reloader=False)