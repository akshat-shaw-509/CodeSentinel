"""
CodeSentinel Phase 2 Unified Evaluation Harness.

Fairly compares:
  - ``vector_only``    : dense ChromaDB cosine/similarity search
  - ``bm25_only``      : lexical BM25 with code-aware tokenization
  - ``hybrid``         : global BM25 + Vector fused via RRF
  - ``hybrid_rerank``  : global Hybrid (fetch_k) + CrossEncoder reranking

Computes:
  - Retrieval metrics: Hit@K, Recall@K, Precision@K, MRR, nDCG@K
  - Diagnostics: identifier-heavy vs conceptual subsets, per-category breakdown
  - Latency breakdown: retrieval_ms, rerank_ms, end_to_end_ms
  - Answer quality (``--mode e2e``): Faithfulness, Answer Correctness,
    Abstention confusion matrix (TP/TN/FP/FN, Acc/P/R/F1), and
    Citation Verification (deterministic validity/coverage + optional LLM support)
  - Reproducible reports: JSON, CSV (per-query), and Markdown summary

Usage:
    # Retrieval + BM25/Vector diagnostics (local HF embeddings, no paid API):
    python -m eval.phase2_eval --labels eval/eval_dev_v4.json --mode retrieval --output-dir eval/reports --prefix codesentinel_dev_v4

    # Full end-to-end (requires running OpenAI-compatible chat LLM):
    python -m eval.phase2_eval --labels eval/eval_dev_v4.json --mode e2e --output-dir eval/reports --prefix codesentinel_dev_v4_e2e
"""
from __future__ import annotations

import argparse
import os
import statistics
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from eval.answer_metrics import (
    aggregate_citation_metrics,
    compute_abstention_metrics,
    evaluate_answer_correctness,
    evaluate_faithfulness,
    is_abstention,
    verify_citations_eval,
)
from eval.eval_metrics import (
    hit_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    relevance_flags,
)
from eval.reporting import (
    build_reproducibility_metadata,
    get_git_commit_sha,
    get_git_remote_url,
    write_reports,
)
from eval.schema import EvalSample, load_dataset_metadata, load_eval_dataset


def _safe_avg(values: Sequence[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    return round(statistics.fmean(nums), 4) if nums else None


def _check_llm_endpoint_reachable(base_url: str, timeout: float = 2.0) -> Tuple[bool, str]:
    """Quick non-intrusive reachability check for local OpenAI-compatible endpoints."""
    if not base_url:
        return True, "default_openai"
    if "localhost" not in base_url and "127.0.0.1" not in base_url:
        return True, "remote_endpoint"
    probe = base_url.rstrip("/")
    if probe.endswith("/v1"):
        probe = probe + "/models"
    try:
        with urllib.request.urlopen(probe, timeout=timeout):
            return True, "reachable"
    except Exception as exc:
        return False, f"Local LLM endpoint '{base_url}' unreachable: {exc}"


def _build_judge_models():
    """Reuse CodeSentinel's configured chat LLM & embeddings as judges."""
    from langchain_openai import ChatOpenAI

    from app.config import config
    from app.rag.embedding import get_embedding_model

    judge_llm = ChatOpenAI(
        model=config.OPENAI_MODEL,
        temperature=0,
        api_key=config.OPENAI_API_KEY or "not-needed",
        base_url=config.OPENAI_BASE_URL or None,
        timeout=180,
        max_retries=1,
    )
    judge_embeddings = get_embedding_model()
    return judge_llm, judge_embeddings


def _run_strategy(
    *,
    key: str,
    display_name: str,
    samples: Sequence[EvalSample],
    k: int,
    retrieve_fn: Callable[[EvalSample], Tuple[List[Any], float, float]],
    mode: str,
    repo_root: Optional[str],
    judge_llm: Any = None,
    judge_embeddings: Any = None,
    use_ragas: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Evaluate one retrieval strategy over all samples."""
    from app.agent.context_builder import build_context
    from app.agent.graph import _compute_confidence, validate_node
    from app.agent.researcher import ResearchAgent
    from app.guardrails import cap_context_budget, redact_secrets

    per_query: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    answer_samples: List[Dict[str, Any]] = []
    abstention_records: List[Dict[str, Any]] = []
    citation_records: List[Dict[str, Any]] = []

    for sample in samples:
        t_total_start = time.monotonic()
        retrieved_docs: List[Any] = []
        retrieval_ms = 0.0
        rerank_ms = 0.0
        err_msg = ""
        try:
            retrieved_docs, retrieval_ms, rerank_ms = retrieve_fn(sample)
        except Exception as exc:
            err_msg = f"retrieval_error: {exc}"
            errors.append({"strategy": display_name, "id": sample.id, "error": err_msg[:240]})

        retrieved_files = [
            str((getattr(d, "metadata", {}) or {}).get("file") or (getattr(d, "metadata", {}) or {}).get("filename") or "")
            for d in retrieved_docs[:k]
        ]

        row: Dict[str, Any] = {
            "id": sample.id,
            "question": sample.question,
            "query_category": sample.query_category,
            "source_type": sample.source_type,
            "is_answerable": sample.is_answerable,
            "identifier_heavy": sample.identifier_heavy,
            "expected_sources": list(sample.expected_sources),
            "retrieved_files": retrieved_files,
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "end_to_end_ms": None,
            "hit_at_k": None,
            "recall_at_k": None,
            "precision_at_k": None,
            "mrr": None,
            "ndcg_at_k": None,
            "abstained": None,
            "confidence": None,
            "faithfulness": None,
            "answer_correctness": None,
            "citation_validity_rate": None,
            "citation_coverage": None,
            "citation_support_rate": None,
            "invalid_citation_count": None,
            "error": err_msg,
        }

        if sample.is_answerable and not err_msg:
            flags = relevance_flags(retrieved_docs, sample.expected_sources, k=k)
            row["hit_at_k"] = hit_at_k(flags)
            row["recall_at_k"] = round(recall_at_k(flags, len(sample.expected_sources)), 4)
            row["precision_at_k"] = round(precision_at_k(flags, k), 4)
            row["mrr"] = round(mrr(flags), 4)
            row["ndcg_at_k"] = round(ndcg_at_k(flags, len(sample.expected_sources), k), 4)

        if mode == "e2e" and not err_msg:
            try:
                context = build_context(retrieved_docs[:k])
                safe_ctx, _ = redact_secrets(context)
                capped_ctx, _ = cap_context_budget(safe_ctx)
                chunks_text = [redact_secrets(d.page_content)[0] for d in retrieved_docs[:k]]
                chunks_meta = [dict(getattr(d, "metadata", {}) or {}) for d in retrieved_docs[:k]]

                if not retrieved_docs:
                    answer = "Insufficient context: no content was retrieved."
                    tool_ctx = ""
                    tool_calls: List[dict] = []
                    term_reason = "empty_context"
                else:
                    answer, tool_ctx, tool_calls, term_reason = ResearchAgent().answer(
                        query=sample.question,
                        retrieved_context=capped_ctx,
                    )

                validated = validate_node({
                    "query": sample.question,
                    "source_type": sample.source_type,
                    "_raw_docs": retrieved_docs[:k],
                    "retrieved_context": context,
                    "retrieved_chunks_text": chunks_text,
                    "retrieved_chunks_meta": chunks_meta,
                    "tool_context": tool_ctx,
                    "tool_calls": tool_calls,
                    "guardrail_report": {},
                    "answer": answer,
                    "confidence": "low",
                    "termination_reason": term_reason,
                    "iteration": 1,
                })
                final_answer = validated["answer"]
                confidence = validated["confidence"]
                did_abstain = is_abstention(final_answer, confidence)
                cite_res = verify_citations_eval(
                    final_answer,
                    chunks_meta,
                    chunks_text,
                    tool_context=tool_ctx,
                    repo_root=repo_root,
                    judge_llm=judge_llm,
                )
                row["abstained"] = did_abstain
                row["confidence"] = confidence
                row["answer"] = final_answer
                row["termination_reason"] = validated.get("termination_reason", term_reason)
                row["tool_calls_count"] = len(tool_calls)
                row["citation_validity_rate"] = cite_res["citation_validity_rate"]
                row["citation_coverage"] = cite_res["citation_coverage"]
                row["citation_support_rate"] = cite_res["citation_support_rate"]
                row["invalid_citation_count"] = cite_res["invalid_citation_count"]
                # Keep confidence computation aligned with deterministic guardrail
                _ = _compute_confidence

                abstention_records.append({
                    "id": sample.id,
                    "is_answerable": sample.is_answerable,
                    "abstained": did_abstain,
                    "answer": final_answer,
                    "confidence": confidence,
                })
                citation_records.append({"id": sample.id, **cite_res})
                answer_samples.append({
                    "id": sample.id,
                    "question": sample.question,
                    "answer": final_answer,
                    "contexts": chunks_text,
                    "ground_truth": sample.ground_truth,
                    "confidence": confidence,
                })
            except Exception as exc:
                gen_err = f"generation_error: {exc}"
                row["error"] = (row["error"] + "; " if row["error"] else "") + gen_err
                errors.append({"strategy": display_name, "id": sample.id, "error": gen_err[:240]})

        row["end_to_end_ms"] = round((time.monotonic() - t_total_start) * 1000.0, 2)
        per_query.append(row)

    # Aggregate retrieval metrics strictly over answerable queries
    ans_rows = [r for r in per_query if r["is_answerable"] and r["hit_at_k"] is not None]
    retrieval_agg = {
        "n_answerable": len(ans_rows),
        "hit_at_k": _safe_avg([r["hit_at_k"] for r in ans_rows]),
        "recall_at_k": _safe_avg([r["recall_at_k"] for r in ans_rows]),
        "precision_at_k": _safe_avg([r["precision_at_k"] for r in ans_rows]),
        "mrr": _safe_avg([r["mrr"] for r in ans_rows]),
        "ndcg_at_k": _safe_avg([r["ndcg_at_k"] for r in ans_rows]),
    }

    latency_agg = {
        "retrieval_avg": _safe_avg([r["retrieval_ms"] for r in per_query]),
        "rerank_avg": _safe_avg([r["rerank_ms"] for r in per_query]),
        "end_to_end_avg": _safe_avg([r["end_to_end_ms"] for r in per_query]),
    }

    answer_quality: Dict[str, Any] = {
        "faithfulness_mean": None,
        "faithfulness_method": "skipped_retrieval_only",
        "answer_correctness_mean": None,
        "answer_correctness_method": "skipped_retrieval_only",
        "abstention": None,
        "citations": None,
    }

    if mode == "e2e" and answer_samples:
        faith = evaluate_faithfulness(answer_samples, judge_llm=judge_llm, use_ragas=use_ragas)
        corr = evaluate_answer_correctness(
            answer_samples,
            judge_llm=judge_llm,
            judge_embeddings=judge_embeddings,
            use_ragas=use_ragas,
        )
        faith_map = {r["id"]: r["score"] for r in faith["per_query"]}
        corr_map = {r["id"]: r["score"] for r in corr["per_query"]}
        for row in per_query:
            if row["id"] in faith_map:
                row["faithfulness"] = faith_map[row["id"]]
            if row["id"] in corr_map:
                row["answer_correctness"] = corr_map[row["id"]]

        answer_quality = {
            "faithfulness_mean": faith["mean"],
            "faithfulness_method": faith["method"],
            "faithfulness_n_scored": faith["n_scored"],
            "faithfulness_n_errored": faith["n_errored"],
            "answer_correctness_mean": corr["mean"],
            "answer_correctness_method": corr["method"],
            "answer_correctness_n_scored": corr["n_scored"],
            "answer_correctness_n_errored": corr["n_errored"],
            "abstention": compute_abstention_metrics(abstention_records),
            "citations": aggregate_citation_metrics(citation_records),
        }

    return {
        "key": key,
        "name": display_name,
        "retrieval": retrieval_agg,
        "latency_ms": latency_agg,
        "answer_quality": answer_quality,
        "per_query": per_query,
    }, errors


def build_diagnostics(strategies: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Build honest BM25 vs Vector diagnostics across subsets and categories."""
    by_key = {s["key"]: {r["id"]: r for r in s["per_query"] if r.get("is_answerable")} for s in strategies}
    if not by_key:
        return {}

    sample_ids = sorted(next(iter(by_key.values())).keys())

    def _subset_stats(ids: Sequence[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n": len(ids)}
        for kname, short in [
            ("vector_only", "vector"),
            ("bm25_only", "bm25"),
            ("hybrid", "hybrid"),
            ("hybrid_rerank", "hybrid_rerank"),
        ]:
            rows = [by_key[kname][i] for i in ids if kname in by_key and i in by_key[kname]]
            out[f"{short}_mrr"] = _safe_avg([r.get("mrr") for r in rows])
            out[f"{short}_hit"] = _safe_avg([r.get("hit_at_k") for r in rows])
            out[f"{short}_recall"] = _safe_avg([r.get("recall_at_k") for r in rows])
        return out

    base_map = next(iter(by_key.values()))
    ident_ids = [i for i in sample_ids if base_map[i].get("identifier_heavy")]
    concept_ids = [i for i in sample_ids if not base_map[i].get("identifier_heavy")]

    by_category: Dict[str, List[str]] = defaultdict(list)
    for i in sample_ids:
        by_category[str(base_map[i].get("query_category") or "unknown")].append(i)

    return {
        "identifier_vs_conceptual": {
            "identifier_heavy": _subset_stats(ident_ids),
            "conceptual_or_prose": _subset_stats(concept_ids),
        },
        "by_category": {cat: _subset_stats(ids) for cat, ids in sorted(by_category.items())},
    }


def run_phase2_evaluation(
    *,
    labels_path: Path,
    mode: str = "retrieval",
    k: int = 5,
    repo_path: Optional[Path] = None,
    repo_url: str = "",
    commit_sha: str = "",
    chroma_dir: Optional[Path] = None,
    sqlite_path: Optional[Path] = None,
    reset_index: bool = False,
    output_dir: Path = Path("eval/reports"),
    prefix: Optional[str] = None,
    limit: Optional[int] = None,
    use_ragas: bool = True,
    strategies_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Execute Phase 2 evaluation and write JSON, CSV, and Markdown reports."""
    from dotenv import load_dotenv

    load_dotenv(".env")
    from app.config import config

    # Allow isolated ChromaDB / SQLite paths for external repo evaluation
    orig_chroma = config.CHROMA_PERSIST_DIR
    orig_db = config.DATABASE_URL
    orig_roots = config.ALLOWED_INDEX_ROOTS
    if chroma_dir is not None:
        chroma_dir.mkdir(parents=True, exist_ok=True)
        config.CHROMA_PERSIST_DIR = str(chroma_dir)
    if sqlite_path is not None:
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        config.DATABASE_URL = f"sqlite:///{sqlite_path.as_posix()}"

    try:
        # Reset cached singletons only when targeting an isolated DB/Chroma directory
        if chroma_dir is not None or sqlite_path is not None:
            import app.db as app_db
            import app.rag.vectordb as vdb_mod

            vdb_mod._store = None
            app_db.engine = app_db.create_engine(
                config.DATABASE_URL,
                connect_args={"check_same_thread": False} if "sqlite" in config.DATABASE_URL else {},
            )
            app_db.SessionLocal = app_db.sessionmaker(bind=app_db.engine, autocommit=False, autoflush=False)
            app_db.init_db()

        if repo_path is not None:
            abs_repo = os.path.realpath(str(repo_path))
            if abs_repo not in config.ALLOWED_INDEX_ROOTS:
                config.ALLOWED_INDEX_ROOTS = (*config.ALLOWED_INDEX_ROOTS, abs_repo)
            from app.services.indexing import index_code_repository_with_stats

            stats = index_code_repository_with_stats(abs_repo, reset=reset_index)
            print(
                f"Indexed {abs_repo}: chunks={stats.total_chunks} "
                f"(added={stats.files_added}, unchanged={stats.files_unchanged}, failed={stats.files_failed})"
            )

        from app.agent.reranker import rerank
        from app.agent.retriever import RetrieverAgent
        from app.rag.vectordb import get_vector_store

        samples = load_eval_dataset(labels_path)
        ds_meta = load_dataset_metadata(labels_path)
        if limit is not None:
            samples = samples[: max(0, limit)]

        store = get_vector_store()
        if store.count() == 0:
            raise RuntimeError("Vector store is empty. Index a repository first or pass --repo-path.")

        retriever = RetrieverAgent()
        notes: List[str] = []
        judge_llm = None
        judge_embeddings = None
        effective_mode = mode

        if mode == "e2e":
            reachable, reason = _check_llm_endpoint_reachable(config.OPENAI_BASE_URL)
            if not reachable:
                raise RuntimeError(
                    f"End-to-end LLM evaluation cannot run: {reason}. "
                    "Start your configured LLM server (e.g. Ollama) or configure a cloud OpenAI-compatible API key."
                )
            judge_llm, judge_embeddings = _build_judge_models()

        def _vector_fn(it: EvalSample) -> Tuple[List[Any], float, float]:
            t0 = time.monotonic()
            filt = {"source_type": it.source_type} if it.source_type else None
            docs = store.db.similarity_search(it.question, k=k, filter=filt)
            return docs, (time.monotonic() - t0) * 1000.0, 0.0

        def _bm25_fn(it: EvalSample) -> Tuple[List[Any], float, float]:
            t0 = time.monotonic()
            if it.source_type:
                docs = store.filter_search(it.question, source_type=it.source_type, k=k, bm25_weight=1.0, vector_weight=0.0)
            else:
                docs = store.search(it.question, k=k, bm25_weight=1.0, vector_weight=0.0)
            return docs, (time.monotonic() - t0) * 1000.0, 0.0

        def _hybrid_fn(it: EvalSample) -> Tuple[List[Any], float, float]:
            t0 = time.monotonic()
            if it.source_type:
                docs = store.filter_search(
                    it.question,
                    source_type=it.source_type,
                    k=k,
                    bm25_weight=config.BM25_WEIGHT,
                    vector_weight=config.VECTOR_WEIGHT,
                )
            else:
                docs = store.search(
                    it.question,
                    k=k,
                    bm25_weight=config.BM25_WEIGHT,
                    vector_weight=config.VECTOR_WEIGHT,
                )
            return docs, (time.monotonic() - t0) * 1000.0, 0.0

        def _hybrid_rerank_fn(it: EvalSample) -> Tuple[List[Any], float, float]:
            t0 = time.monotonic()
            pool = retriever.retrieve(it.question, source_type=it.source_type)
            ret_ms = (time.monotonic() - t0) * 1000.0
            t1 = time.monotonic()
            ranked = rerank(it.question, pool, top_k=k)
            rr_ms = (time.monotonic() - t1) * 1000.0
            return ranked, ret_ms, rr_ms

        all_strategies = [
            ("vector_only", "Vector-only", _vector_fn),
            ("bm25_only", "BM25-only", _bm25_fn),
            ("hybrid", f"Hybrid ({config.BM25_WEIGHT:.2f}/{config.VECTOR_WEIGHT:.2f})", _hybrid_fn),
            ("hybrid_rerank", f"Hybrid + Rerank (cap={config.MAX_RERANK_CANDIDATES})", _hybrid_rerank_fn),
        ]
        if strategies_filter:
            allowed = set(strategies_filter)
            all_strategies = [s for s in all_strategies if s[0] in allowed]

        # Warm up embedding + reranker once outside timed measurements? Record note honestly.
        notes.append(
            "Timings include first-query cold warmup for whichever strategy executes first; "
            "compare warmed latencies across subsequent queries."
        )
        notes.append(f"Total indexed chunks in ChromaDB collection during run: {store.count()}.")

        strategy_results: List[Dict[str, Any]] = []
        all_errors: List[Dict[str, str]] = []
        repo_root_str = str(repo_path.resolve()) if repo_path else str(Path.cwd().resolve())

        for key, label, fn in all_strategies:
            print(f"Evaluating strategy: {label} ({len(samples)} samples, mode={effective_mode})...", flush=True)
            res, errs = _run_strategy(
                key=key,
                display_name=label,
                samples=samples,
                k=k,
                retrieve_fn=fn,
                mode=effective_mode,
                repo_root=repo_root_str,
                judge_llm=judge_llm,
                judge_embeddings=judge_embeddings,
                use_ragas=use_ragas,
            )
            strategy_results.append(res)
            all_errors.extend(errs)

        resolved_sha = commit_sha or get_git_commit_sha(repo_path)
        resolved_url = repo_url or get_git_remote_url(repo_path)
        metadata = build_reproducibility_metadata(
            dataset_name=str(ds_meta.get("dataset_name") or labels_path.stem),
            dataset_version=str(ds_meta.get("dataset_version") or "legacy"),
            repo_url=resolved_url,
            commit_sha=resolved_sha,
            mode=effective_mode,
            k=k,
            extra={
                "labels_path": str(labels_path).replace("\\", "/"),
                "total_samples": len(samples),
                "answerable_samples": sum(1 for s in samples if s.is_answerable),
                "unanswerable_samples": sum(1 for s in samples if not s.is_answerable),
                "doc_samples": sum(1 for s in samples if s.source_type == "doc"),
                "indexed_chunks": store.count(),
            },
        )

        report = {
            "metadata": metadata,
            "strategies": strategy_results,
            "diagnostics": build_diagnostics(strategy_results),
            "errors": all_errors,
            "notes": notes,
        }

        out_prefix = prefix or f"{labels_path.stem}_{effective_mode}"
        paths = write_reports(report, output_dir, out_prefix)
        print(f"Saved reports: json={paths['json']} csv={paths['csv']} md={paths['markdown']}")
        return report
    finally:
        config.CHROMA_PERSIST_DIR = orig_chroma
        config.DATABASE_URL = orig_db
        config.ALLOWED_INDEX_ROOTS = orig_roots


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeSentinel Phase 2 Evaluation Runner.")
    parser.add_argument("--labels", type=Path, required=True, help="Path to evaluation JSON dataset.")
    parser.add_argument("--mode", choices=["retrieval", "e2e"], default="retrieval")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repo-path", type=Path, default=None, help="Optional repo path to index/verify.")
    parser.add_argument("--repo-url", type=str, default="", help="Source repo URL recorded in report.")
    parser.add_argument("--commit-sha", type=str, default="", help="Exact commit SHA recorded in report.")
    parser.add_argument("--chroma-dir", type=Path, default=None, help="Isolated ChromaDB directory.")
    parser.add_argument("--sqlite-path", type=Path, default=None, help="Isolated SQLite metadata DB path.")
    parser.add_argument("--reset-index", action="store_true", help="Rebuild index from scratch before eval.")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/reports"))
    parser.add_argument("--prefix", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-ragas", action="store_true", help="Skip RAGAS and use transparent LLM judges.")
    parser.add_argument(
        "--strategies",
        type=str,
        default="",
        help="Comma-separated subset: vector_only,bm25_only,hybrid,hybrid_rerank",
    )
    args = parser.parse_args()

    strat_filter = [s.strip() for s in args.strategies.split(",") if s.strip()] or None
    run_phase2_evaluation(
        labels_path=args.labels,
        mode=args.mode,
        k=args.k,
        repo_path=args.repo_path,
        repo_url=args.repo_url,
        commit_sha=args.commit_sha,
        chroma_dir=args.chroma_dir,
        sqlite_path=args.sqlite_path,
        reset_index=args.reset_index,
        output_dir=args.output_dir,
        prefix=args.prefix,
        limit=args.limit,
        use_ragas=not args.no_ragas,
        strategies_filter=strat_filter,
    )


if __name__ == "__main__":
    main()
