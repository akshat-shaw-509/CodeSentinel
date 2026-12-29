"""
Retrieval Evaluation & Ablation Harness for CodeSentinel.

Computes standard IR metrics (Hit@K, Recall@K, MRR, nDCG@K) plus abstention
accuracy on unanswerable queries, broken down by query intent.

Usage (requires indexed repo + OPENAI_API_KEY in .env):
    python -m eval.eval_metrics --repo-path . --k 5 --output METRICS.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence


def _norm_path(path: str) -> str:
    """Normalize OS path separators for portable file matching."""
    return path.replace("\\", "/").lstrip("./").lower()


def _is_relevant(doc_meta: Dict[str, Any], expected_files: Sequence[str]) -> bool:
    """Return True if a retrieved chunk comes from any expected file."""
    doc_file = _norm_path(str(doc_meta.get("file") or doc_meta.get("filename") or ""))
    if not doc_file:
        return False
    for target in expected_files:
        norm_target = _norm_path(target)
        if doc_file == norm_target or doc_file.endswith(norm_target):
            return True
    return False


def relevance_flags(
    docs: Sequence[Any], expected_files: Sequence[str], k: int
) -> List[int]:
    """Convert top-k retrieved Documents into binary relevance labels (1/0)."""
    seen_files = set()
    flags: List[int] = []
    for doc in docs[:k]:
        meta = getattr(doc, "metadata", {}) or {}
        if _is_relevant(meta, expected_files):
            key = _norm_path(str(meta.get("file") or meta.get("filename") or ""))
            # Count each expected file at most once for Recall@K fairness.
            flags.append(1 if key not in seen_files else 0)
            seen_files.add(key)
        else:
            flags.append(0)
    return flags


def hit_at_k(flags: Sequence[int]) -> float:
    return 1.0 if any(flags) else 0.0


def recall_at_k(flags: Sequence[int], total_relevant: int) -> float:
    if total_relevant <= 0:
        return 0.0
    return min(1.0, sum(flags) / total_relevant)


def mrr(flags: Sequence[int]) -> float:
    for idx, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(flags: Sequence[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0 or k <= 0:
        return 0.0
    dcg = sum(flag / math.log2(idx + 1) for idx, flag in enumerate(flags[:k], start=1))
    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def abstained(answer: str, confidence: str) -> bool:
    """Heuristic check for proper refusal on unanswerable questions."""
    if (confidence or "").lower() == "low":
        return True
    lowered = (answer or "").lower()
    markers = (
        "insufficient context",
        "not found in",
        "does not contain",
        "does not implement",
        "no content was retrieved",
        "cannot determine",
        "not mentioned in the provided",
    )
    return any(m in lowered for m in markers)


def abstention_accuracy(records: Iterable[Dict[str, Any]]) -> Optional[float]:
    unanswerable = [r for r in records if not r.get("answerable", True)]
    if not unanswerable:
        return None
    correct = sum(1 for r in unanswerable if abstained(r.get("answer", ""), r.get("confidence", "")))
    return correct / len(unanswerable)


def aggregate_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Mean retrieval metrics and latency across answerable query rows."""
    if not rows:
        return {"hit_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0, "latency_ms": 0.0}
    return {
        "hit_at_k": statistics.fmean(r["hit_at_k"] for r in rows),
        "recall_at_k": statistics.fmean(r["recall_at_k"] for r in rows),
        "mrr": statistics.fmean(r["mrr"] for r in rows),
        "ndcg_at_k": statistics.fmean(r["ndcg_at_k"] for r in rows),
        "latency_ms": statistics.fmean(r["latency_ms"] for r in rows),
    }


def summarize_by_intent(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("intent", "unknown")].append(row)
    return {intent: aggregate_metrics(items) for intent, items in sorted(grouped.items())}


def format_ablation_markdown(results: Sequence[Dict[str, Any]], k: int, n_queries: int) -> str:
    lines = [
        f"### Retrieval Ablation Summary (K={k}, N={n_queries} answerable queries)",
        "",
        f"| Configuration | Hit@{k} | Recall@{k} | MRR | nDCG@{k} | Avg Latency (ms) | Abstention Acc |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        abst = f"{r['abstention_acc'] * 100:.1f}%" if r.get("abstention_acc") is not None else "n/a"
        lines.append(
            f"| {r['name']} | {r['hit_at_k']:.3f} | {r['recall_at_k']:.3f} | "
            f"{r['mrr']:.3f} | {r['ndcg_at_k']:.3f} | {r['latency_ms']:.0f} | {abst} |"
        )
    return "\n".join(lines)


def load_labels(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def _evaluate_mode(
    name: str,
    labels: Sequence[Dict[str, Any]],
    k: int,
    retrieve_fn: Callable[[Dict[str, Any]], List[Any]],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for item in labels:
        if not item.get("answerable", True):
            continue
        t0 = time.monotonic()
        docs = retrieve_fn(item)
        latency_ms = (time.monotonic() - t0) * 1000.0
        expected = item.get("expected_files", [])
        flags = relevance_flags(docs, expected, k=k)
        rows.append(
            {
                "id": item.get("id"),
                "intent": item.get("intent", "unknown"),
                "hit_at_k": hit_at_k(flags),
                "recall_at_k": recall_at_k(flags, len(expected)),
                "mrr": mrr(flags),
                "ndcg_at_k": ndcg_at_k(flags, len(expected), k),
                "latency_ms": latency_ms,
            }
        )
    summary = aggregate_metrics(rows)
    summary["name"] = name
    summary["by_intent"] = summarize_by_intent(rows)
    summary["abstention_acc"] = None
    return summary


def run_ablation(labels_path: Path, k: int, repo_path: Optional[str], include_agent: bool) -> str:
    """Execute ablation configurations against the indexed VectorStore."""
    from app.agent.graph import run_agent
    from app.agent.intent_routing import get_retrieval_params
    from app.agent.planner import PlannerAgent
    from app.agent.reranker import rerank
    from app.agent.retriever import RetrieverAgent
    from app.config import config
    from app.rag.vectordb import get_vector_store
    from app.services.indexing import index_code_repository

    if repo_path:
        count, abs_repo = index_code_repository(repo_path, reset=True)
        print(f"Indexed {count} chunks from {abs_repo}")

    labels = load_labels(labels_path)
    store = get_vector_store()
    if store.count() == 0:
        raise RuntimeError("Vector store is empty. Pass --repo-path to index a repo first.")

    retriever = RetrieverAgent()
    planner = PlannerAgent() if include_agent else None
    results: List[Dict[str, Any]] = []

    results.append(
        _evaluate_mode(
            "Vector-only baseline",
            labels,
            k,
            lambda it: store.db.similarity_search(
                it["query"],
                k=k,
                filter={"source_type": it["source_type"]} if it.get("source_type") else None,
            ),
        )
    )

    def _hybrid_fixed(it: Dict[str, Any]) -> List[Any]:
        st = it.get("source_type")
        if st:
            return store.filter_search(
                it["query"],
                source_type=st,
                k=k,
                bm25_weight=config.BM25_WEIGHT,
                vector_weight=config.VECTOR_WEIGHT,
            )
        return store.search(
            it["query"],
            k=k,
            bm25_weight=config.BM25_WEIGHT,
            vector_weight=config.VECTOR_WEIGHT,
        )

    results.append(_evaluate_mode("Hybrid (fixed 0.4/0.6)", labels, k, _hybrid_fixed))

    def _hybrid_intent(it: Dict[str, Any]) -> List[Any]:
        params = get_retrieval_params(it.get("intent"))
        st = it.get("source_type")
        if st:
            return store.filter_search(
                it["query"],
                source_type=st,
                k=k,
                bm25_weight=params.bm25_weight,
                vector_weight=params.vector_weight,
            )
        return store.search(
            it["query"],
            k=k,
            bm25_weight=params.bm25_weight,
            vector_weight=params.vector_weight,
        )

    results.append(_evaluate_mode("Hybrid + Intent routing", labels, k, _hybrid_intent))

    def _hybrid_intent_rerank(it: Dict[str, Any]) -> List[Any]:
        docs = retriever.retrieve(
            it["query"], source_type=it.get("source_type"), intent=it.get("intent")
        )
        return rerank(it["query"], docs, top_k=k)

    results.append(_evaluate_mode("Hybrid + Intent + Rerank", labels, k, _hybrid_intent_rerank))

    if include_agent and planner is not None:
        def _planned_rerank(it: Dict[str, Any]) -> List[Any]:
            plan = planner.plan(it["query"])
            docs = retriever.retrieve_multi(
                plan.get("sub_queries") or [it["query"]],
                source_type=it.get("source_type"),
                intent=plan.get("intent"),
            )
            rerank_q = plan.get("rewritten_query") or it["query"]
            return rerank(rerank_q, docs, top_k=k)

        results.append(
            _evaluate_mode("Planner (HyDE+Multi) + Intent + Rerank", labels, k, _planned_rerank)
        )

        # Full end-to-end abstention check on unanswerable queries
        abst_records: List[Dict[str, Any]] = []
        for it in labels:
            if not it.get("answerable", True):
                out = run_agent(it["query"], source_type=it.get("source_type"))
                abst_records.append(
                    {
                        "answerable": False,
                        "answer": out.get("answer", ""),
                        "confidence": out.get("confidence", "low"),
                    }
                )
        results[-1]["abstention_acc"] = abstention_accuracy(abst_records)

    n_answerable = sum(1 for item in labels if item.get("answerable", True))
    return format_ablation_markdown(results, k=k, n_queries=n_answerable)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CodeSentinel retrieval ablation evals.")
    parser.add_argument(
        "--labels", type=Path, default=Path("eval/eval_labels.json"), help="Path to eval JSON."
    )
    parser.add_argument("--repo-path", type=str, default=None, help="Optional repo path to index.")
    parser.add_argument("--k", type=int, default=5, help="Cutoff K for retrieval metrics.")
    parser.add_argument(
        "--include-agent",
        action="store_true",
        help="Also run Planner (HyDE+multi-query) and unanswerable abstention checks (uses LLM).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write Markdown table to file.")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required to run live embeddings/LLM ablations.")

    markdown = run_ablation(args.labels, args.k, args.repo_path, args.include_agent)
    print(markdown)
    if args.output:
        args.output.write_text(markdown + "\n", encoding="utf-8")
        print(f"\nSaved report to {args.output}")


if __name__ == "__main__":
    main()
