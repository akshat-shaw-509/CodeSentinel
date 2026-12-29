# CodeSentinel

**Multi-agent code & document RAG system built with LangGraph, intent-adaptive hybrid retrieval (BM25 + vector RRF), cross-encoder/LLM reranking, and `tree-sitter` AST chunking.**

![CI](https://github.com/<your-username>/CodeSentinel/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

CodeSentinel indexes Python repositories and technical documents (`.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.xls`) into a unified knowledge base and answers questions using a bounded, self-correcting 5-stage agent pipeline rather than naive single-shot vector search.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> P["Stage 1: Plan\nRewrite + Sub-queries\n+ HyDE + Intent"]
    P --> R["Stage 2: Retrieve\nIntent-adaptive BM25/Vector\nRRF Fusion (fetch_k)"]
    R --> RR["Stage 3: Rerank\nCrossEncoder (Path A)\nor LLM Scorer (Path B)"]
    RR --> CF["Stage 4: Context Fusion\nRanked Headers + Truncation"]
    CF --> RV["Stage 5: Review\nAnswer + Confidence\n+ Follow-up Queries"]
    RV -->|"confidence != high\nand followups\nand iter < MAX"| R
    RV -->|"high or max iter"| OUT["Structured Response\n+ QueryLog Telemetry"]
```

### Key LLM & RAG Engineering Features

- **5-stage LangGraph pipeline** (`app/agent/graph.py`): query rewriting, multi-angle decomposition, HyDE hypothetical passages, expanded-pool retrieval, reranking, context fusion, and confidence-gated iterative retrieval.
- **Intent-adaptive hybrid retrieval** (`app/agent/intent_routing.py`): classifies every query into one of 7 intents (`find_definition`, `find_config`, `explain_usage`, `identify_bug`, `trace_logic`, `compare_implementations`, `summarize_module`). Exact-match lookups lean heavily on BM25 with tight fetch pools; broad reasoning intents lean on dense embeddings with wider candidate pools before reranking.
- **Reciprocal Rank Fusion (RRF)**: merges BM25 keyword search and ChromaDB HNSW vector search without brittle score normalization across retrievers.
- **Dual-path reranking** (`app/agent/reranker.py`): automatically uses a local `sentence-transformers` CrossEncoder (`ms-marco-MiniLM-L-6-v2`) when installed (`pip install -e ".[rerank]"`), or falls back to batched LLM scoring with zero extra dependencies.
- **Structure-aware chunking**:
  - **Code:** `tree-sitter` AST extraction of Python functions and classes with line-range metadata (`app/rag/parser.py`).
  - **Docs:** Markdown header breadcrumbs, PDFMiner boilerplate filtering, DOCX paragraphs, and Excel sheets rendered as TSV blocks (`app/rag/doc_chunker.py`).
- **Fail-soft persistence & deduplication**: SQLAlchemy (`IndexedSource`, `QueryLog`) tracks SHA-256 content hashes (skipping redundant re-embedding on unchanged uploads), lightweight repo fingerprints, version history, and per-query telemetry (`intent`, `confidence`, `iterations`, `latency_ms`).
- **OpenAI & OpenRouter compatible**: auto-routes `sk-or-...` keys to OpenRouter (`app/config.py`).

---

## Quickstart

### Option 1: Docker Compose (Recommended)

```bash
cp .env.example .env
# Add your OPENAI_API_KEY (or OpenRouter sk-or-... key) to .env
docker compose up --build
```

- FastAPI docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

### Option 2: Local Development

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # Add ".[rerank]" for local CrossEncoder, ".[eval]" for RAGAS

cp .env.example .env
# Set OPENAI_API_KEY in .env

# Terminal 1 — FastAPI backend
uvicorn app.main:app --reload

# Terminal 2 — Streamlit UI
streamlit run frontend/app.py
```

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Liveness check |
| `GET` | `/api/v1/stats` | Chunk counts, hybrid search status, retrieval weights |
| `GET` | `/api/v1/sources` | Persisted index version history |
| `GET` | `/api/v1/queries/recent` | Recent `QueryLog` telemetry rows |
| `POST` | `/api/v1/ask` | Query indexed code/docs (`source_type`: `"code"`, `"doc"`, or omit for cross-search) |
| `POST` | `/api/v1/index/local` | Index a local Python repository directory |
| `POST` | `/api/v1/index/document` | Index a local document file |
| `POST` | `/api/v1/index/upload` | Upload & index `.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.xls` (max 50 MB) |

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI or OpenRouter (`sk-or-...`) API key |
| `OPENAI_BASE_URL` | auto | Custom OpenAI-compatible endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model for planner, reviewer, and LLM reranker fallback |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for ChromaDB |
| `INTENT_ROUTING_ENABLED` | `true` | Toggle intent-adaptive BM25/vector weights & pool sizing |
| `RETRIEVER_FETCH_K` | `20` | Base candidate pool fetched before reranking |
| `RERANKER_TOP_K` | `5` | Chunks kept after reranking |
| `MAX_RAG_ITERATIONS` | `2` | Cap on self-correction retrieval loops |
| `DATABASE_URL` | `sqlite:///./data/codesentinel.db` | SQLAlchemy URL (SQLite, Postgres, or MySQL) |

---

## Testing & Evaluation

### Unit Tests & Linting (No API Key Required)

```bash
ruff check app eval tests
pytest -m "not integration"
```

### Retrieval & Agent Ablations

```bash
# Compare Vector-only vs. Hybrid (fixed) vs. Hybrid + Intent vs. Hybrid + Intent + Rerank
python -m eval.eval_metrics --repo-path . --k 5 --output METRICS.md

# Include Planner (HyDE + multi-query) and unanswerable abstention accuracy
python -m eval.eval_metrics --repo-path . --k 5 --include-agent --output METRICS.md

# Optional end-to-end RAGAS metrics against a running backend
python -m eval.ragas_eval --api-base http://localhost:8000/api/v1 --labels eval/eval_labels.json
```

See [`METRICS.md`](METRICS.md) for the benchmark table and dataset details (`eval/eval_labels.json`).

---

## Design Decisions & Trade-offs

- **Explainable intent lookup table vs. learned router:** `intent_routing.py` uses an explicit table of BM25/vector weights and `fetch_k` multipliers so retrieval shifts can be reasoned about, tuned from ablation results, and rolled back cleanly via `INTENT_ROUTING_ENABLED=false`.
- **Fail-soft metadata store:** Logging or deduplication errors never fail a user's `/ask` request.
- **In-memory BM25 caveat:** Currently `VectorStore._corpus` is held in memory only; after a process restart, searches fall back to pure vector search until documents are re-indexed in that process lifetime. Hydrating `_corpus` from Chroma on startup is the top item on the roadmap.

## Known Limitations & Roadmap

- Hydrate BM25 `_corpus` from Chroma on startup and cache `BM25Retriever` across queries.
- Include `chunk_index` in document deduplication keys so distinct chunks on the same page/section never collide.
- Replace regex JSON/markdown parsing in `planner.py` and `reviewer.py` with Pydantic `with_structured_output()`.
- Track per-stage latency, token usage, and estimated USD cost in `QueryLog`.
- Scope repository resets to `source_type="code"` so re-indexing a repo doesn't clear uploaded docs.
- Add deterministic citation verification against retrieved chunk line ranges.

## License

[MIT](LICENSE)
