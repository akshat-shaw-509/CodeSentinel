import os

from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    _raw_base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()
    OPENAI_BASE_URL: str = (
        _raw_base_url
        if _raw_base_url
        else ("https://openrouter.ai/api/v1" if OPENAI_API_KEY.startswith("sk-or-") else "")
    )
    _is_openrouter: bool = "openrouter.ai" in OPENAI_BASE_URL.lower()
    _raw_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    OPENAI_MODEL: str = (
        f"openai/{_raw_model}"
        if _is_openrouter and "/" not in _raw_model
        else _raw_model
    )
    EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY", OPENAI_API_KEY).strip()
    EMBEDDING_BASE_URL: str = os.getenv("EMBEDDING_BASE_URL", "").strip()
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "fastembed").strip().lower()
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    HF_TOKEN: str = os.getenv("HF_TOKEN", "").strip()
    CHROMA_PERSIST_DIR: str = os.getenv(
        "CHROMA_PERSIST_DIR",
        os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma"),
    )
    CHUNK_SIZE_LINES: int = int(os.getenv("CHUNK_SIZE_LINES", "50"))
    RETRIEVER_TOP_K: int = int(
        os.getenv("RETRIEVER_TOP_K", os.getenv("RETRIEVE_TOP_K", "5"))
    )
    ANSWER_MAX_TOKENS: int = int(
        os.getenv("ANSWER_MAX_TOKENS", os.getenv("REVIEWER_MAX_TOKENS", "4096"))
    )
    ANSWER_CACHE_TTL_SECONDS: int = int(os.getenv("ANSWER_CACHE_TTL_SECONDS", "600"))
    ANSWER_CACHE_MAX_ENTRIES: int = int(os.getenv("ANSWER_CACHE_MAX_ENTRIES", "128"))
    SEMANTIC_CACHE_ENABLED: bool = os.getenv("SEMANTIC_CACHE_ENABLED", "true").lower() == "true"
    SEMANTIC_CACHE_THRESHOLD: float = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.94"))

    # Document chunking
    DOC_CHUNK_SIZE: int = int(os.getenv("DOC_CHUNK_SIZE", "1000"))
    DOC_CHUNK_OVERLAP: int = int(os.getenv("DOC_CHUNK_OVERLAP", "100"))

    # Global hybrid search weights (BM25 + dense vector via RRF)
    VECTOR_WEIGHT: float = float(os.getenv("VECTOR_WEIGHT", "0.75"))
    BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "0.25"))

    # File Upload
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "./data/uploads")
    # Max upload size in bytes (default 50 MB)
    MAX_UPLOAD_BYTES: int = int(
        os.getenv("MAX_UPLOAD_BYTES", os.getenv("MAX_UPLOAD_SIZE", str(50 * 1024 * 1024)))
    )

    # Retrieval: fetch a larger pool for the reranker to re-order
    RETRIEVER_FETCH_K: int = int(os.getenv("RETRIEVER_FETCH_K", "20"))
    # Reranker: toggle, model name, candidate cap, and how many chunks survive
    RERANKER_ENABLED: bool = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
    RERANKER_MODEL: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ).strip()
    RERANKER_TOP_K: int = int(os.getenv("RERANKER_TOP_K", "5"))
    MAX_RERANK_CANDIDATES: int = int(os.getenv("MAX_RERANK_CANDIDATES", "15"))

    # Context fusion: max characters per chunk in the prompt
    MAX_CHARS_PER_CHUNK: int = int(os.getenv("MAX_CHARS_PER_CHUNK", "1200"))

    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./data/codesentinel.db")

    # Layer 4 — Read-only agent tools (single bounded tool-using agent)
    TOOLS_ENABLED: bool = os.getenv("TOOLS_ENABLED", "true").lower() == "true"
    MAX_TOOL_CALLS: int = int(os.getenv("MAX_TOOL_CALLS", "4"))
    TOOL_MAX_READ_LINES: int = int(os.getenv("TOOL_MAX_READ_LINES", "200"))
    TOOL_MAX_GREP_MATCHES: int = int(os.getenv("TOOL_MAX_GREP_MATCHES", "30"))
    TOOL_MAX_OUTPUT_CHARS: int = int(os.getenv("TOOL_MAX_OUTPUT_CHARS", "4000"))

    # Layer 6 — Guardrails (input checks, secret redaction, context budget, citation check)
    GUARDRAILS_ENABLED: bool = os.getenv("GUARDRAILS_ENABLED", "true").lower() == "true"
    MAX_QUERY_CHARS: int = int(os.getenv("MAX_QUERY_CHARS", "2000"))
    MAX_TOTAL_CONTEXT_CHARS: int = int(os.getenv("MAX_TOTAL_CONTEXT_CHARS", "12000"))
    PROMPT_INJECTION_ACTION: str = os.getenv("PROMPT_INJECTION_ACTION", "block").strip().lower()
    REDACT_SECRETS_ENABLED: bool = os.getenv("REDACT_SECRETS_ENABLED", "true").lower() == "true"
    VERIFY_CITATIONS_ENABLED: bool = os.getenv("VERIFY_CITATIONS_ENABLED", "true").lower() == "true"

    # Layer 8 — Observability (structured logging, tracing status, metrics)
    LOG_FORMAT: str = os.getenv("LOG_FORMAT", "text").strip().lower()
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()

    # Basic API security (optional API key + allowed indexing roots)
    CODESENTINEL_API_KEY: str = os.getenv("CODESENTINEL_API_KEY", "").strip()
    _raw_allowed_roots: str = os.getenv("ALLOWED_INDEX_ROOTS", "").strip()
    ALLOWED_INDEX_ROOTS: tuple[str, ...] = tuple(
        os.path.realpath(os.path.expanduser(p.strip()))
        for p in _raw_allowed_roots.split(",")
        if p.strip()
    ) or (
        os.path.realpath(os.getcwd()),
        os.path.realpath(os.getenv("UPLOAD_DIR", "./data/uploads")),
    )

config = Config()
