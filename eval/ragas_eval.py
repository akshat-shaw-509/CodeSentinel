"""
Optional RAGAS end-to-end generation evaluation against a running CodeSentinel API.

Updated for Phase 2 / ``ragas 0.4.x`` column names (``user_input``, ``response``,
``retrieved_contexts``, ``reference``), includes ``faithfulness`` and
``answer_correctness``, supports both legacy and Phase 2 dataset schemas,
and saves per-query + aggregate scores cleanly.

Requires optional deps:
    pip install -e ".[eval]"

Usage:
    python -m eval.ragas_eval --api-base http://127.0.0.1:8000/api/v1 --labels eval/eval_dev_v4.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import requests

from eval.schema import load_eval_dataset


def _build_judge_models():
    """Build RAGAS judge LLM and embeddings from CodeSentinel's .env config."""
    from langchain_openai import ChatOpenAI

    from app.config import config
    from app.rag.embedding import get_embedding_model

    judge_llm = ChatOpenAI(
        model=config.OPENAI_MODEL,
        temperature=0,
        api_key=config.OPENAI_API_KEY or None,
        base_url=config.OPENAI_BASE_URL or None,
        timeout=180,
    )
    judge_embeddings = get_embedding_model()
    return judge_llm, judge_embeddings


def collect_responses(
    api_base: str, labels: List[Dict[str, Any]], timeout: int
) -> Dict[str, List[Any]]:
    """
    Query /ask for each answerable label and collect dataset columns.

    Keeps the legacy keys (``question``, ``answer``, ``contexts``,
    ``ground_truth``) for backward compatibility; ``_to_ragas_dataset_dict``
    maps them to ``ragas 0.4.x`` columns before calling ``evaluate()``.
    """
    questions: List[str] = []
    answers: List[str] = []
    contexts: List[List[str]] = []
    ground_truths: List[str] = []
    total = len(labels)
    for idx, item in enumerate(labels, start=1):
        qid = item.get("id", f"q{idx}")
        question = item.get("question") or item.get("query") or ""
        ground_truth = item.get("ground_truth") or item.get("reference_answer") or ""
        print(f"[{idx}/{total}] Asking {qid}: {question[:70]}", flush=True)
        resp = requests.post(
            f"{api_base}/ask",
            json={"query": question, "source_type": item.get("source_type")},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        questions.append(question)
        answers.append(payload["answer"])
        contexts.append(payload.get("retrieved_chunks_text", []))
        ground_truths.append(ground_truth)
    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


def _to_ragas_dataset_dict(data: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
    """Map legacy dataset columns to ``ragas 0.4.x`` single-turn schema."""
    return {
        "user_input": list(data["question"]),
        "response": list(data["answer"]),
        "retrieved_contexts": list(data["contexts"]),
        "reference": list(data["ground_truth"]),
    }


def _extract_scores(result: Any) -> Dict[str, Any]:
    """Safely extract aggregate and per-query scores from ragas 0.4.x EvaluationResult."""
    if hasattr(result, "to_pandas"):
        df = result.to_pandas()
        numeric_cols = [c for c in df.columns if c not in ("id", "user_input", "response", "retrieved_contexts", "reference")]
        aggregate: Dict[str, Any] = {}
        for col in numeric_cols:
            vals = [float(v) for v in df[col].tolist() if isinstance(v, (int, float)) and math.isfinite(float(v))]
            aggregate[col] = round(sum(vals) / len(vals), 4) if vals else None
        per_query = []
        for _, row in df.iterrows():
            entry: Dict[str, Any] = {}
            for col in numeric_cols:
                v = row[col]
                entry[col] = round(float(v), 4) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None
            per_query.append(entry)
        return {"aggregate": aggregate, "per_query": per_query}
    return {"aggregate": dict(result), "per_query": []}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation against /api/v1/ask.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--labels", type=Path, default=Path("eval/eval_labels.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/ragas_results.json"))
    parser.add_argument("--timeout", type=int, default=300, help="Per-query HTTP timeout (s).")
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional cap on number of queries to evaluate."
    )
    args = parser.parse_args()

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise SystemExit(
            'RAGAS dependencies missing. Install with: pip install -e ".[eval]"'
        ) from exc

    samples = [s.to_dict() for s in load_eval_dataset(args.labels) if s.is_answerable]
    if args.limit is not None:
        samples = samples[: max(0, args.limit)]

    ids = [s["id"] for s in samples]
    data = collect_responses(args.api_base, samples, timeout=args.timeout)
    dataset = Dataset.from_dict(_to_ragas_dataset_dict(data))
    judge_llm, judge_embeddings = _build_judge_models()

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_correctness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    scores = _extract_scores(result)
    for idx, qid in enumerate(ids):
        if idx < len(scores["per_query"]):
            scores["per_query"][idx]["id"] = qid

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
