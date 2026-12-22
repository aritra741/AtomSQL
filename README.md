# AtomSQL

Interactive demonstration of **atom-level NL↔SQL alignment** and **cross-model agreement** for text-to-SQL. Prepared for VLDB.

Part of my work on [NL-to-SQL](https://www.aritramazumder.com/nl-to-sql/).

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

| UI label           | Backend                         | Required env            |
|--------------------|---------------------------------|-------------------------|
| Qwen 2.5           | Ollama (`OLLAMA_MODEL`)         | local `ollama serve`    |
| GPT-5              | OpenAI Chat Completions         | `OPENAI_API_KEY`        |
| Claude Sonnet 5    | Anthropic Messages              | `ANTHROPIC_API_KEY`     |
| Gemini 3.1 Pro     | Google Generative Language      | `GEMINI_API_KEY`        |
| Llama 4 Maverick   | OpenRouter                      | `OPENROUTER_API_KEY`    |
| DeepSeek V4        | DeepSeek, or OpenRouter fallback | `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY` |

T5SQL and SQLCoder were local GPU models and are no longer used. Keys can live in a `.env` file next to `server.py`.

```bash
# optional
export OLLAMA_MODEL=qwen2.5:3b-instruct
export OPENAI_MODEL=gpt-5
export ANTHROPIC_MODEL=claude-sonnet-5
export GEMINI_MODEL=gemini-3.1-pro-preview
export OPENROUTER_LLAMA_MODEL=meta-llama/llama-4-maverick
export OPENROUTER_DEEPSEEK_MODEL=deepseek/deepseek-v4-flash
export ATOMSQL_DEBUG=1          # print alignment matrices
export ATOMSQL_PORT=8501
export ATOMSQL_CACHE=1          # cache per-model SQL by question+schema (default on)
# export ATOMSQL_API_CACHE=api_cache.json
```

Successful model SQL answers are cached in `api_cache.json` keyed by question, schema, UI model, and backend model id. Alignment and scoring still recompute on every run. Set `ATOMSQL_CACHE=0` to disable.

## Repository layout

```
server.py                 Flask app: pages + /api/run + /api/click
atomsql/
  pipeline.py             End-to-end generate → align → score
  models.py               Ollama + OpenAI / Anthropic / Gemini / OpenRouter adapters
  cache.py                Persistent per-model SQL response cache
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
  "enabled_models": ["GPT-5", "Claude Sonnet 5", "Qwen 2.5"],
  "beta": 2.0,
  "lambda_model_pref": 0.15
}
```

`POST /api/click` records a preferred NL↔SQL atom pair.

`GET /api/schemas` and `GET /api/schema/<db_id>` serve the Spider catalog in `data/tables.json`.

## Citation

If you use AtomSQL, please cite:

Aritra Mazumder, Parth Desai, Fuheng Zhao, and Anna Fariha. AtomSQL: Interactive Disambiguation of NL-to-SQL via User-Guided Atom-Level Alignment. PVLDB, 19(12): 4514–4517, 2026.

[PDF](https://www.vldb.org/pvldb/vol19/p4514-mazumder.pdf)

```bibtex
@article{mazumder2026atomsql,
  title     = {{AtomSQL}: Interactive Disambiguation of {NL}-to-{SQL} via User-Guided Atom-Level Alignment},
  author    = {Mazumder, Aritra and Desai, Parth and Zhao, Fuheng and Fariha, Anna},
  journal   = {Proceedings of the {VLDB} Endowment},
  volume    = {19},
  number    = {12},
  pages     = {4514--4517},
  year      = {2026},
  url       = {https://www.vldb.org/pvldb/vol19/p4514-mazumder.pdf}
}
```
