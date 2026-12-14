# DocRAG (working name)

Ask questions about a set of PDFs and get short answers with page-level citations.
Answers whose citations fail a check are withheld instead of shown.

The check: every number in a sentence, and at least half of the new words it adds
(`SUPPORT_MIN_OVERLAP`), must appear in the chunk it cites. If not, the model gets one retry.

Known limits: it matches words, not meaning. A wrong answer that reuses the source's words can
still pass, a bare "Yes [1]" is not checked, and a correct answer without a citation is withheld.

> Week 1 version: ingestion, vector search, cited answers (CLI).
> Full README (results table, architecture diagram, demo) comes in Week 3.

## Run locally

Needs: Python 3.11+, Docker Desktop, Ollama.

```bash
# 1. models
ollama pull nomic-embed-text
ollama pull phi4-mini

# 2. database (Postgres + pgvector on port 5433)
docker compose up -d

# 3. python env
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env

# 4. put PDFs in data/docs/, then
python -m app.ingest data/docs
python -m app.answer "your question here"

# tests
pytest
```

## Layout

```
app/
  config.py      settings from .env
  pdf_loader.py  PDF -> cleaned text per page (PyMuPDF)
  chunker.py     page text -> overlapping word windows, page number kept
  llm.py         Ollama embeddings + chat
  db.py          save chunks, vector search (pgvector, cosine distance)
  ingest.py      CLI: load a folder of PDFs
  answer.py      CLI: retrieve, answer, check citations, retry once, else refuse
db/schema.sql    table + HNSW vector index + full-text index
tests/           unit tests (no DB or Ollama needed)
```
