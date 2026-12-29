"""
Optional RAGAS end-to-end generation evaluation against a running CodeSentinel API.

Requires optional deps:
    pip install -e ".[eval]"

Usage:
    python -m eval.ragas_eval --api-base http://localhost:8000/api/v1 --labels eval/eval_labels.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation against /api/v1/ask.")
    parser.add_argument("--api-base", default="http://localhost:8000/api/v1")
    parser.add_argument("--labels", type=Path, default=Path("eval/eval_labels.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/ragas_results.json"))
    args = parser.parse_args()

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise SystemExit(
            'RAGAS dependencies missing. Install with: pip install -e ".[eval]"'
        ) from exc

    labels = [
        item
        for item in json.loads(args.labels.read_text(encoding="utf-8"))
        if item.get("answerable", True)
    ]

    questions, answers, contexts, ground_truths = [], [], [], []
    for item in labels:
        resp = requests.post(
            f"{args.api_base}/ask",
            json={"query": item["query"], "source_type": item.get("source_type")},
            timeout=120,
        )
        resp.raise_for_status()
        payload = resp.json()
        questions.append(item["query"])
        answers.append(payload["answer"])
        contexts.append(payload.get("retrieved_chunks_text", []))
        ground_truths.append(item.get("reference_answer", ""))

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    scores = dict(result)
    args.output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
