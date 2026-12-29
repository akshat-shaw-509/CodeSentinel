"""Unit tests for eval/eval_metrics.py math and golden dataset schema."""
import math
from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.agent.planner import VALID_INTENTS
from eval.eval_metrics import (
    abstained,
    abstention_accuracy,
    aggregate_metrics,
    format_ablation_markdown,
    hit_at_k,
    load_labels,
    mrr,
    ndcg_at_k,
    recall_at_k,
    relevance_flags,
)


def test_relevance_flags_deduplicates_same_file_for_recall():
    docs = [
        Document(page_content="a", metadata={"file": "app/agent/graph.py"}),
        Document(page_content="b", metadata={"file": "app/agent/graph.py"}),
        Document(page_content="c", metadata={"file": "app/agent/reviewer.py"}),
    ]
    flags = relevance_flags(docs, ["app/agent/graph.py", "app/agent/reviewer.py"], k=3)
    assert flags == [1, 0, 1]


def test_ir_metrics_exact_values():
    flags = [0, 1, 0, 1]
    assert hit_at_k(flags) == 1.0
    assert recall_at_k(flags, total_relevant=2) == 1.0
    assert recall_at_k(flags, total_relevant=4) == 0.5
    assert mrr(flags) == pytest.approx(0.5)

    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(flags, total_relevant=2, k=4) == pytest.approx(expected_dcg / expected_idcg)


def test_ir_metrics_zero_edge_cases():
    assert hit_at_k([0, 0]) == 0.0
    assert recall_at_k([0, 0], total_relevant=0) == 0.0
    assert mrr([0, 0]) == 0.0
    assert ndcg_at_k([0, 0], total_relevant=2, k=2) == 0.0


def test_abstention_helpers():
    assert abstained("Insufficient context to answer.", "high") is True
    assert abstained("Some guess", "low") is True
    assert abstained("Found in app/config.py line 10.", "high") is False

    acc = abstention_accuracy(
        [
            {"answerable": True, "answer": "ok", "confidence": "high"},
            {"answerable": False, "answer": "Insufficient context.", "confidence": "medium"},
            {"answerable": False, "answer": "Definitely in redis.py!", "confidence": "high"},
        ]
    )
    assert acc == pytest.approx(0.5)


def test_format_ablation_markdown_contains_table():
    agg = aggregate_metrics(
        [{"hit_at_k": 1.0, "recall_at_k": 0.5, "mrr": 0.5, "ndcg_at_k": 0.6, "latency_ms": 120.0}]
    )
    agg["name"] = "Hybrid"
    agg["abstention_acc"] = 1.0
    md = format_ablation_markdown([agg], k=5, n_queries=1)
    assert "| Hybrid |" in md
    assert "100.0%" in md


def test_golden_eval_labels_schema_and_existing_files():
    labels_path = Path("eval/eval_labels.json")
    labels = load_labels(labels_path)
    assert len(labels) >= 14

    intents_seen = set()
    has_unanswerable = False
    for item in labels:
        assert item["id"]
        assert item["query"]
        assert item["intent"] in VALID_INTENTS
        intents_seen.add(item["intent"])
        if item.get("answerable", True):
            assert item["expected_files"], f"{item['id']} must list expected_files"
            for rel_path in item["expected_files"]:
                assert Path(rel_path).exists(), f"Missing ground-truth file: {rel_path}"
        else:
            has_unanswerable = True

    assert intents_seen == VALID_INTENTS
    assert has_unanswerable is True
