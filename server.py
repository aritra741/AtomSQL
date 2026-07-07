from flask import Flask, request, jsonify, send_from_directory
from backend import (
    generate_three_sqls,
    load_memory_store,
    save_memory_store,
    update_H_with_click,
    update_model_pref,
)

app = Flask(__name__, static_folder="static")

@app.get("/")
def index():
    return send_from_directory("static", "index.html")

@app.post("/api/run")
def run():
    data = request.get_json(force=True) or {}
    question = data.get("question", "")
    schema_json = data.get("schema_json", {})
    result = generate_three_sqls(question, schema_json)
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