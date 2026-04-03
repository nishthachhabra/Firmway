# Firmway RAG – Company Intelligence System

A Retrieval-Augmented Generation (RAG) system that lets you ask natural-language questions about a database of ~935 German manufacturing "Hidden Champion" companies.

## Architecture

```
Question (CLI)
      │
      ▼
┌─────────────────────────────────────────┐
│           Query Analyser (LLM)          │  ← Extracts filters & search intent
└─────────────────────────────────────────┘
      │
      ▼ SQL filter + semantic query
┌─────────────────────────────────────────┐
│   PostgreSQL / pgvector (Neon DB)       │  ← Stores rows + embeddings
│   • Metadata filter  (WHERE clause)     │
│   • Vector similarity search            │
└─────────────────────────────────────────┘
      │
      ▼ top-k context rows
┌─────────────────────────────────────────┐
│         Answer Generator (LLM)          │  ← Synthesises final answer
└─────────────────────────────────────────┘
      │
      ▼
  Answer (CLI)
```

### Key design decisions

| Decision | Rationale |
|---|---|
| **pgvector on Neon** | Keeps vector store and relational data in one place; no additional infra |
| **Two-stage retrieval** | A fast metadata pre-filter (industry, size, location) narrows the candidate set before the expensive ANN scan, keeping latency low and results relevant |
| **Query analysis first** | A lightweight LLM call extracts structured filters from free text so we don't embed irrelevant tokens into the semantic query |
| **`text-embedding-3-small`** | Good quality-cost balance for 935 rows; can be swapped for a local model |
| **Chunked ingestion with upsert** | `ON CONFLICT DO NOTHING` makes re-ingestion idempotent – safe to re-run |
| **Rich composite text for embedding** | `Name + Industry + Description` gives the vector meaningful semantic signal |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# fill in ANTHROPIC_API_KEY, DATABASE_URL, and optionally OPENAI_API_KEY
```

### 3. Ingest data

```bash
python ingest.py
```

This creates the `companies` table (with `pgvector` extension), generates embeddings for every row, and bulk-inserts them. Running it again is safe (idempotent).

### 4. Chat

```bash
python chat.py
```

Type any question and press Enter. Type `exit` or `quit` to stop.

## Example questions

```
> Which companies work in medical equipment manufacturing?
> Who are the largest automation companies in Bavaria?
> Tell me about companies focused on sustainable energy in Germany
> Find hidden champions in chemical manufacturing with more than 1000 employees
> What companies are based in Stuttgart and work in electronics?
```

## Running tests

```bash
pytest tests/ -v
```

## Project layout

```
firmway-rag/
├── ingest.py          # One-time data ingestion + embedding
├── chat.py            # Interactive CLI chat loop
├── rag.py             # Core RAG pipeline (query → retrieve → answer)
├── db.py              # Database helpers (connect, query, upsert)
├── embeddings.py      # Embedding generation (OpenAI or local fallback)
├── companies.csv      # Source data (935 German companies)
├── tests/
│   ├── test_rag.py
│   └── test_db.py
├── .env.example
├── requirements.txt
└── README.md
```

## Scaling / future improvements

- **Larger dataset**: Switch to `HNSW` index (already used) which scales to millions of rows
- **Re-ranking**: Add a cross-encoder re-ranker between retrieval and generation for higher precision
- **Streaming answers**: Use the Anthropic streaming API for faster time-to-first-token
- **Observability**: Structured logging per query (latency, tokens used, retrieved IDs) ready for ingestion into Datadog / Grafana
- **Benchmarking**: `tests/test_rag.py` includes an eval harness – add golden Q&A pairs and run `pytest --benchmark` to track retrieval quality over time
