"""
Reproducible JSON, CSV, and Markdown evaluation report writer for Phase 2.

Explicitly uses an allowlist for config metadata so API keys and tokens can
never leak into saved evaluation artifacts.
"""
from __future__ import annotations

import csv
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from app.guardrails import redact_secrets


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def get_git_commit_sha(repo_path: Optional[Path] = None) -> str:
    """Return current HEAD commit SHA for reproducibility, or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_path) if repo_path else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_git_remote_url(repo_path: Optional[Path] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"],
            cwd=str(repo_path) if repo_path else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        url = out.strip()
        # Strip embedded credentials if any exist in the remote URL
        redacted, _ = redact_secrets(url)
        return redacted
    except Exception:
        return ""


def build_reproducibility_metadata(
    *,
    dataset_name: str,
    dataset_version: str,
    repo_url: str = "",
    commit_sha: str = "",
    mode: str = "retrieval",
    k: int = 5,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a secret-free metadata snapshot for any evaluation run."""
    from app.config import config

    meta: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "repo_url": repo_url,
        "commit_sha": commit_sha or "unknown",
        "mode": mode,
        "k": k,
        "models": {
            "chat_model": config.OPENAI_MODEL,
            "embedding_provider": config.EMBEDDING_PROVIDER,
            "embedding_model": config.OPENAI_EMBEDDING_MODEL,
            "reranker_enabled": config.RERANKER_ENABLED,
            "reranker_model": config.RERANKER_MODEL,
        },
        "retrieval_config": {
            "bm25_weight": config.BM25_WEIGHT,
            "vector_weight": config.VECTOR_WEIGHT,
            "retriever_fetch_k": config.RETRIEVER_FETCH_K,
            "retriever_top_k": config.RETRIEVER_TOP_K,
            "reranker_top_k": config.RERANKER_TOP_K,
            "max_rerank_candidates": config.MAX_RERANK_CANDIDATES,
            "max_tool_calls": config.MAX_TOOL_CALLS,
        },
        "environment": {
            "python": platform.python_version(),
            "chromadb": _pkg_version("chromadb"),
            "rank_bm25": _pkg_version("rank-bm25"),
            "sentence_transformers": _pkg_version("sentence-transformers"),
            "ragas": _pkg_version("ragas"),
            "langgraph": _pkg_version("langgraph"),
        },
    }
    if extra:
        meta["extra"] = extra
    return meta


def _fmt(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def _fmt_ms(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.0f}"


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a clear, interview-ready Markdown evaluation report."""
    meta = report.get("metadata", {})
    models = meta.get("models", {})
    strategies: Sequence[Dict[str, Any]] = report.get("strategies", [])
    k = meta.get("k", 5)

    lines: List[str] = [
        f"# CodeSentinel Phase 2 Evaluation — {meta.get('dataset_name', 'unknown')}",
        "",
        f"- **Dataset:** `{meta.get('dataset_name')}` (version `{meta.get('dataset_version', 'unknown')}`)",
        f"- **Mode:** `{meta.get('mode', 'retrieval')}` | **K:** `{k}` | **Timestamp (UTC):** `{meta.get('timestamp_utc', '')}`",
    ]
    if meta.get("repo_url"):
        lines.append(f"- **Repository:** {meta['repo_url']} (`{meta.get('commit_sha', 'unknown')}`)")
    elif meta.get("commit_sha"):
        lines.append(f"- **Commit SHA:** `{meta['commit_sha']}`")
    lines.extend([
        f"- **Embeddings:** `{models.get('embedding_provider')}` / `{models.get('embedding_model')}`",
        f"- **Reranker:** `{models.get('reranker_model')}` (enabled=`{models.get('reranker_enabled')}`)",
        f"- **Chat/Judge LLM:** `{models.get('chat_model')}`",
        "",
        "## 1. Strategy Comparison (Retrieval + Answer Quality + Latency)",
        "",
        f"| Strategy | Hit@{k} | Recall@{k} | Precision@{k} | MRR | nDCG@{k} | Ret (ms) | Rerank (ms) | E2E (ms) | Faithfulness | Correctness | Abstention F1 | Cite Valid | Cite Support |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for s in strategies:
        ret = s.get("retrieval", {})
        lat = s.get("latency_ms", {})
        ans = s.get("answer_quality", {})
        abst = ans.get("abstention", {}) or {}
        cite = ans.get("citations", {}) or {}
        lines.append(
            f"| {s['name']} "
            f"| {_fmt(ret.get('hit_at_k'))} "
            f"| {_fmt(ret.get('recall_at_k'))} "
            f"| {_fmt(ret.get('precision_at_k'))} "
            f"| {_fmt(ret.get('mrr'))} "
            f"| {_fmt(ret.get('ndcg_at_k'))} "
            f"| {_fmt_ms(lat.get('retrieval_avg'))} "
            f"| {_fmt_ms(lat.get('rerank_avg'))} "
            f"| {_fmt_ms(lat.get('end_to_end_avg'))} "
            f"| {_fmt(ans.get('faithfulness_mean'))} "
            f"| {_fmt(ans.get('answer_correctness_mean'))} "
            f"| {_fmt(abst.get('f1'))} "
            f"| {_fmt_pct(cite.get('citation_validity_rate'))} "
            f"| {_fmt_pct(cite.get('citation_support_rate'))} |"
        )

    # Category & identifier-heavy diagnostics (use primary hybrid_rerank or last strategy)
    diag = report.get("diagnostics", {})
    ident_cmp = diag.get("identifier_vs_conceptual")
    if ident_cmp:
        lines.extend([
            "",
            "## 2. BM25 vs Vector Diagnostic (Identifier-Heavy vs Conceptual Queries)",
            "",
            f"| Subset | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Vector Hit@{k} | BM25 Hit@{k} | Hybrid Hit@{k} | Rerank Hit@{k} |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for subset_name, stats in ident_cmp.items():
            lines.append(
                f"| {subset_name} | {stats.get('n', 0)} "
                f"| {_fmt(stats.get('vector_mrr'))} "
                f"| {_fmt(stats.get('bm25_mrr'))} "
                f"| {_fmt(stats.get('hybrid_mrr'))} "
                f"| {_fmt(stats.get('hybrid_rerank_mrr'))} "
                f"| {_fmt(stats.get('vector_hit'))} "
                f"| {_fmt(stats.get('bm25_hit'))} "
                f"| {_fmt(stats.get('hybrid_hit'))} "
                f"| {_fmt(stats.get('hybrid_rerank_hit'))} |"
            )

    by_cat = diag.get("by_category")
    if by_cat:
        lines.extend([
            "",
            "## 3. Retrieval Breakdown by Query Category",
            "",
            f"| Category | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Hybrid+Rerank Recall@{k} |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cat, stats in sorted(by_cat.items()):
            lines.append(
                f"| `{cat}` | {stats.get('n', 0)} "
                f"| {_fmt(stats.get('vector_mrr'))} "
                f"| {_fmt(stats.get('bm25_mrr'))} "
                f"| {_fmt(stats.get('hybrid_mrr'))} "
                f"| {_fmt(stats.get('hybrid_rerank_mrr'))} "
                f"| {_fmt(stats.get('hybrid_rerank_recall'))} |"
            )

    # Abstention confusion matrix if present
    for s in strategies:
        abst = (s.get("answer_quality", {}) or {}).get("abstention")
        if abst and abst.get("total", 0) > 0:
            lines.extend([
                "",
                f"## 4. Abstention Confusion Matrix ({s['name']})",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| TP (unanswerable → abstained) | {abst['tp']} |",
                f"| TN (answerable → answered) | {abst['tn']} |",
                f"| FP (answerable → abstained) | {abst['fp']} |",
                f"| FN (unanswerable → answered) | {abst['fn']} |",
                f"| Accuracy | {_fmt_pct(abst.get('accuracy'))} |",
                f"| Precision | {_fmt_pct(abst.get('precision'))} |",
                f"| Recall | {_fmt_pct(abst.get('recall'))} |",
                f"| F1 | {_fmt(abst.get('f1'))} |",
            ])

    errors = report.get("errors", [])
    if errors:
        lines.extend(["", "## Failed Queries & Errors", ""])
        for err in errors[:30]:
            lines.append(f"- `{err.get('strategy', '?')}` / `{err.get('id', '?')}`: {err.get('error', '')}")

    notes = report.get("notes", [])
    if notes:
        lines.extend(["", "## Notes & Limitations", ""])
        for note in notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"


def write_reports(
    report: Dict[str, Any],
    output_dir: Path,
    prefix: str,
) -> Dict[str, Path]:
    """Write JSON, CSV (per-query), and Markdown reports to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}.json"
    csv_path = output_dir / f"{prefix}.csv"
    md_path = output_dir / f"{prefix}.md"

    # Sanitize serialized JSON as an extra guard against accidental secret leaks
    json_text = json.dumps(report, indent=2, ensure_ascii=False)
    json_text, _ = redact_secrets(json_text)
    json_path.write_text(json_text + "\n", encoding="utf-8")

    # Flatten per-query rows across all strategies for CSV inspection
    csv_rows: List[Dict[str, Any]] = []
    for strat in report.get("strategies", []):
        sname = strat.get("name", "")
        for pq in strat.get("per_query", []):
            csv_rows.append({
                "strategy": sname,
                "id": pq.get("id", ""),
                "query_category": pq.get("query_category", ""),
                "source_type": pq.get("source_type") or "cross",
                "is_answerable": pq.get("is_answerable", True),
                "identifier_heavy": pq.get("identifier_heavy", False),
                "hit_at_k": pq.get("hit_at_k"),
                "recall_at_k": pq.get("recall_at_k"),
                "precision_at_k": pq.get("precision_at_k"),
                "mrr": pq.get("mrr"),
                "ndcg_at_k": pq.get("ndcg_at_k"),
                "retrieval_ms": pq.get("retrieval_ms"),
                "rerank_ms": pq.get("rerank_ms"),
                "end_to_end_ms": pq.get("end_to_end_ms"),
                "abstained": pq.get("abstained"),
                "faithfulness": pq.get("faithfulness"),
                "answer_correctness": pq.get("answer_correctness"),
                "citation_validity_rate": pq.get("citation_validity_rate"),
                "citation_coverage": pq.get("citation_coverage"),
                "citation_support_rate": pq.get("citation_support_rate"),
                "invalid_citation_count": pq.get("invalid_citation_count"),
                "error": pq.get("error", ""),
                "retrieved_files": ";".join(pq.get("retrieved_files") or []),
                "expected_sources": ";".join(pq.get("expected_sources") or []),
            })

    fieldnames = [
        "strategy",
        "id",
        "query_category",
        "source_type",
        "is_answerable",
        "identifier_heavy",
        "hit_at_k",
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "retrieval_ms",
        "rerank_ms",
        "end_to_end_ms",
        "abstained",
        "faithfulness",
        "answer_correctness",
        "citation_validity_rate",
        "citation_coverage",
        "citation_support_rate",
        "invalid_citation_count",
        "error",
        "retrieved_files",
        "expected_sources",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    md_text = render_markdown_report(report)
    md_text, _ = redact_secrets(md_text)
    md_path.write_text(md_text, encoding="utf-8")

    return {"json": json_path, "csv": csv_path, "markdown": md_path}
