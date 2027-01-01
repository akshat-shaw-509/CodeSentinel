# CodeSentinel

**Focused code & document RAG assistant built with FastAPI, ChromaDB, BM25 + RRF hybrid retrieval, CrossEncoder reranking, `tree-sitter` AST chunking, and a single bounded tool-using LangGraph agent.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

CodeSentinel indexes Python repositories and technical documents (`.pdf`, `.md`, `.txt`, `.docx`) into a unified knowledge base and answers questions with grounded, deterministically verified citations.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> Prep["1. Prepare Query\nNormalize & validate\n(preserves identifiers)"]
    Prep --> Ret["2. Hybrid Retrieval\nBM25 (0.25) + Vector (0.75)\nvia RRF (fetch_k=20)"]
    Ret --> RR["3. Rerank\nCrossEncoder (cap=15)\nor LLM fallback"]
    RR --> Ag["4. Bounded Tool-Using Agent\nAnswers directly if enough context;\nelse calls read-only tools (<= MAX_TOOL_CALLS)"]
    Ag --> Val["5. Deterministic Validation\nSecret redaction, exact citations,\nconfidence & safe abstention"]
    Val --> OUT["Answer + Guardrail Report\n+ Request Telemetry"]
```

### Why This Design

Instead of three separate LLM agents (Planner, Researcher, Reviewer) plus HyDE and dynamic query rewriting, CodeSentinel uses **one bounded tool-using LLM agent** paired with **deterministic validation**:

- **Lower latency & cost:** avoids extra LLM calls for planning or self-reviewing every query.
- **Easier to debug & explain:** retrieval uses a single global hybrid config (`BM25_WEIGHT=0.25`, `VECTOR_WEIGHT=0.75`) and predictable tool budgets.
- **Reliable citations:** exact repo-relative path matching, line-range containment, and document page/section verification run deterministically in Python — never left to an LLM's self-rating.

### Core Engineering Features

- **AST-aware code & document ingestion** (`app/rag/parser.py`, `app/rag/doc_chunker.py`):
  - **Python:** `tree-sitter` parsing preserving functions, methods (splitting large classes), classes, decorators, module-level imports/constants, and `__main__` blocks with syntax-error fallback.
  - **Documents:** per-page PDF extraction (`pypdf`) with conservative repeated-header filtering, Markdown header breadcrumbs, UTF-8-safe TXT splitting, and stdlib ZIP/XML DOCX parsing (headings + paragraphs + tables).
- **Reliable incremental indexing** (`app/services/indexing.py`, `app/rag/vectordb.py`):
  - File-level SHA-256 hashing for added/modified/deleted/renamed files and `CODE_PIPELINE_VERSION` tracking.
  - Failure-safe `VectorStore.apply_changes()` commits (pre-embed → insert → verify → delete stale → swap BM25 corpus).
  - Persistent BM25 corpus hydration on restart with cache invalidation on writes.
- **Hybrid retrieval & reranking** (`app/agent/retriever.py`, `app/agent/reranker.py`):
  - Code-aware BM25 tokenization (preserves snake_case, camelCase, and numeric codes like `404`/`8000`) + ChromaDB dense embeddings fused via Reciprocal Rank Fusion (RRF).
  - Local `sentence-transformers` CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, capped at `MAX_RERANK_CANDIDATES=15`) with safe finite-score checks and order-preserving fallback.
- **Read-only agent tools** (`app/agent/tools.py`, `app/agent/tools_phase2.py`):
  - `search_codebase`, `find_symbol`, `read_file_range`, `grep_codebase` (ReDoS timeout protected), `list_indexed_sources`, `get_file_outline`, `find_callers`, `find_imports` (with relative import resolution), `list_doc_sections`, `read_doc_section`.
  - Deduplicated tool calls, malformed-arg rejection, and partial evidence preservation on tool or LLM failures.
- **Security & guardrails** (`app/guardrails.py`, `app/services/fs_safety.py`, `app/prompts/registry.py`):
  - Canonical `realpath` + `commonpath` filesystem containment and symlink-safe directory traversal.
  - Regex ReDoS timeout protection (`regex`, `0.25s`).
  - Secret redaction for 12 credential formats across context, tool results, logs, and API responses.
  - Prompt-injection heuristics and XML tag-escaped untrusted content boundaries.
  - Optional constant-time API-key auth (`CODESENTINEL_API_KEY`) and `ALLOWED_INDEX_ROOTS`.
  - Exact repo-relative citation verification, line-range containment, completeness check, and safe abstention.
- **Observability** (`app/observability.py`): per-request `X-Request-ID`, structured JSON logging option, SQLite `QueryLog` history, and `/api/v1/metrics`.

---

## Quickstart

### Local Development

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # Add ".[rerank]" for local CrossEncoder, ".[eval]" for RAGAS

cp .env.example .env
# Configure OPENAI_API_KEY (or OpenRouter sk-or-... / Ollama) in .env

# Terminal 1 — FastAPI backend
uvicorn app.main:app --reload

# Terminal 2 — Streamlit UI
streamlit run frontend/app.py
```

### Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

- FastAPI docs: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Liveness check (public) |
| `GET` | `/api/v1/stats` | Chunk counts, hybrid search status, global weights |
| `GET` | `/api/v1/sources` | Persisted index version history |
| `GET` | `/api/v1/queries/recent` | Recent `QueryLog` telemetry rows |
| `GET` | `/api/v1/metrics` | Prometheus-format runtime metrics |
| `GET` | `/api/v1/observability/summary` | Aggregated query telemetry summary |
| `POST` | `/api/v1/ask` | Query indexed code/docs (`source_type`: `"code"`, `"doc"`, or omit) |
| `POST` | `/api/v1/index/local` | Incrementally index a permitted local Python repository |
| `POST` | `/api/v1/index/document` | Index a local `.pdf`, `.md`, `.txt`, or `.docx` file |
| `POST` | `/api/v1/index/upload` | Upload & index `.pdf`, `.md`, `.txt`, or `.docx` (max 50 MB) |

---

## Key Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Chat provider key (OpenAI, OpenRouter, Groq, or Ollama-compatible) |
| `OPENAI_BASE_URL` | auto | Chat provider's OpenAI-compatible endpoint |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model for the single tool-using agent |
| `EMBEDDING_PROVIDER` | `fastembed` | Local ONNX embeddings (`fastembed`) or optional hosted OpenAI-compatible embeddings |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model name; no per-request API charge |
| `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | *(optional)* | Credentials and endpoint for paid hosted embeddings |
| `BM25_WEIGHT` / `VECTOR_WEIGHT` | `0.25` / `0.75` | Global hybrid RRF weights (normalized automatically) |
| `RETRIEVER_FETCH_K` | `20` | Candidate pool fetched before reranking |
| `RERANKER_ENABLED` | `true` | Toggle CrossEncoder / LLM reranking |
| `MAX_RERANK_CANDIDATES` | `15` | Cap on candidates passed to the reranker |
| `TOOLS_ENABLED` / `MAX_TOOL_CALLS` | `true` / `4` | Toggle and bound read-only tool calls |
| `ANSWER_CACHE_TTL_SECONDS` / `ANSWER_CACHE_MAX_ENTRIES` | `600` / `128` | Bounded in-memory exact and semantic answer cache |
| `SEMANTIC_CACHE_ENABLED` / `SEMANTIC_CACHE_THRESHOLD` | `true` / `0.94` | Enable local-embedding similarity matches; only high-confidence answers are reused semantically |
| `CODESENTINEL_API_KEY` | *(unset)* | Optional API key protecting non-health endpoints |
| `ALLOWED_INDEX_ROOTS` | cwd + uploads | Directories permitted for server-side indexing |

---

## Testing & Evaluation

```bash
# Linting & unit tests (no API key required)
ruff check app eval tests frontend
pytest -v

# Guardrail regression check
python -m eval.guardrail_eval

# Retrieval ablation (legacy harness, uses local Hugging Face embeddings or OPENAI_API_KEY)
python -m eval.eval_metrics --labels eval/eval_dev_v3.json --k 5
python -m eval.eval_metrics --labels eval/eval_heldout_v3.json --k 5

# Phase 2 evaluation suite (JSON + CSV + Markdown reports + BM25/Vector diagnostics)
python -m eval.phase2_eval --labels eval/eval_dev_v4.json --mode retrieval --output-dir eval/reports
python -m eval.phase2_eval --labels eval/eval_heldout_v4.json --mode retrieval --output-dir eval/reports

# Full end-to-end answer quality eval (requires live OpenAI-compatible chat LLM)
python -m eval.phase2_eval --labels eval/eval_dev_v4.json --mode e2e --output-dir eval/reports
```

See [`METRICS.md`](METRICS.md) for saved retrieval benchmark results across development, held-out, and external repository (`pallets/itsdangerous`) splits, plus generated artifacts under [`eval/reports/`](eval/reports/).

---

## License

[MIT](LICENSE)
