# AtomSQL

Interactive demonstration of **atom-level NL↔SQL alignment** and **cross-model agreement** for text-to-SQL. Prepared for VLDB.

Given a natural-language question and a database schema, AtomSQL:

1. Runs multiple NL-to-SQL models in parallel
2. Decomposes each query into clause-level SQL atoms
3. Aligns those atoms with phrase-level NL atoms
4. Scores models by agreement, user preference, and click history
5. Lets a user inspect alternatives and steer the next run

The dashboard layout matches the paper figure (panels **A–I**). A screenshot is in [`Demo.png`](Demo.png).

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501).

The default running example is:

> Show two older students who have two pets

on the Spider `pets_1` schema.

### Models

| UI label   | Backend                         | Notes                                      |
|------------|---------------------------------|--------------------------------------------|
| Llama 3.1  | Ollama (`OLLAMA_MODEL`)         | Default local model; start `ollama serve`  |
| T5SQL      | `gaussalgo/T5-LM-Large-text2sql-spider` | Downloaded on first use              |
| SQLCoder   | `defog/sqlcoder-7b-2`           | CUDA + bitsandbytes required               |

Commercial / extra open-source rows in panel A are catalog placeholders for the talk.

```bash
# optional
export OLLAMA_MODEL=qwen2.5:3b-instruct
export ATOMSQL_DEBUG=1          # print alignment matrices
export ATOMSQL_PORT=8501
```

## Repository layout

```
server.py                 Flask app: pages + /api/run + /api/click
atomsql/
  pipeline.py             End-to-end generate → align → score
  models.py               Ollama / T5 / SQLCoder adapters
  sql.py                  Canonicalize SQL, extract clause atoms
  alignment.py            NL atoms and matrices M, U, P, C
  agreement.py            Cross-model support and alternatives
  memory.py               Click-history preference store
  schema.py               Spider schema → prompt / DDL
  config.py               Defaults and model catalog
static/                   Demo UI (panels A–I)
data/tables.json          Spider schemas used by the schema picker
```

## Pipeline

```
question + schema
        │
        ▼
   model adapters ──────────► SQL₁, SQL₂, SQL₃
        │
        ▼
   clause atoms   (SELECT …), (JOIN …), (HAVING …), …
        │
        ▼
   alignment      M  (semantic + support)
                  U  (historical clicks)
                  P  ∝ M · U^β
                  C  = M_raw ⊙ P
        │
        ▼
   model scores   S_final = S_atom · (1 + λ · Pref)
        │
        ▼
   UI payload     best atoms, alternatives, NL↔SQL links, SQL tree
```

Clicking **Prefer this atom** writes `(nl_atom → sql_atom)` into `memory_store.json` and updates the model prior for the next run.

## API

`POST /api/run`

```json
{
  "question": "Show two older students who have two pets",
  "schema_json": { "...": "Spider tables.json record" },
  "enable_ollama": true,
  "enable_t5": false,
  "enable_sqlcoder": false,
  "beta": 2.0,
  "lambda_model_pref": 0.15
}
```

`POST /api/click` records a preferred NL↔SQL atom pair.

`GET /api/schemas` and `GET /api/schema/<db_id>` serve the Spider catalog in `data/tables.json`.
