"""Unit tests for CodeSentinel Phase 2 Evaluation Suite (no paid API calls)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eval.answer_metrics import (
    aggregate_citation_metrics,
    compute_abstention_metrics,
    evaluate_answer_correctness,
    evaluate_faithfulness,
    is_abstention,
    verify_citations_eval,
)
from eval.reporting import build_reproducibility_metadata, render_markdown_report, write_reports
from eval.schema import (
    is_identifier_heavy,
    load_eval_dataset,
    normalize_sample,
    validate_no_split_leakage,
)


class _StubLLM:
    def __init__(self, responder):
        self._responder = responder

    def invoke(self, prompt: str):
        return SimpleNamespace(content=self._responder(prompt))


# ── Schema & dataset validation ──────────────────────────────────────────────


def test_normalize_legacy_and_phase2_schemas():
    legacy = normalize_sample({
        "id": "q1",
        "query": "Where is preprocess_query defined?",
        "intent": "find_definition",
        "source_type": "code",
        "expected_files": ["app/agent/graph.py"],
        "answerable": True,
        "reference_answer": "In app/agent/graph.py",
    })
    assert legacy.question == "Where is preprocess_query defined?"
    assert legacy.expected_sources == ["app/agent/graph.py"]
    assert legacy.ground_truth == "In app/agent/graph.py"
    assert legacy.is_answerable is True
    assert legacy.query_category == "function_lookup"
    assert legacy.identifier_heavy is True

    modern = normalize_sample({
        "id": "m1",
        "question": "What does the architecture section describe?",
        "ground_truth": "Single bounded agent.",
        "expected_sources": ["README.md"],
        "is_answerable": True,
        "query_category": "documentation",
        "source_type": "doc",
        "reference_context": ["## Architecture\nSingle bounded agent."],
    })
    assert modern.query_category == "documentation"
    assert modern.reference_context == ["## Architecture\nSingle bounded agent."]
    assert modern.identifier_heavy is False


@pytest.mark.parametrize(
    "bad_sample",
    [
        "not-a-dict",
        {"id": "x1"},  # missing question
        {"id": "x2", "question": "   "},  # blank question
        {"id": "x3", "question": "ok", "is_answerable": "yes"},  # wrong type
        {"id": "x4", "question": "ok", "source_type": "audio"},  # invalid source_type
        {"id": "x5", "question": "ok", "expected_sources": "app/main.py"},  # not list
        {"id": "x6", "question": "ok", "ground_truth": 123},  # not string
    ],
)
def test_normalize_sample_rejects_malformed_inputs(bad_sample):
    with pytest.raises(ValueError):
        normalize_sample(bad_sample)


def test_load_eval_dataset_rejects_duplicate_ids(tmp_path: Path):
    p = tmp_path / "dup.json"
    p.write_text(json.dumps([
        {"id": "d1", "question": "First?"},
        {"id": "d1", "question": "Second?"},
    ]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate sample id"):
        load_eval_dataset(p)


def test_split_leakage_detection():
    dev = [normalize_sample({"id": "d1", "question": "Where is foo defined?"})]
    held_clean = [normalize_sample({"id": "h1", "question": "Where is bar defined?"})]
    assert validate_no_split_leakage(dev, held_clean) == {
        "duplicate_ids": [],
        "duplicate_questions": [],
    }
    held_leak = [normalize_sample({"id": "d1", "question": "Where is  foo defined"})]
    res = validate_no_split_leakage(dev, held_leak)
    assert res["duplicate_ids"] == ["d1"]
    assert res["duplicate_questions"] == ["where is foo defined"]


def test_identifier_heavy_distinguishes_symbols_from_prose():
    assert is_identifier_heavy("Where is _resolve_safe_path defined?") is True
    assert is_identifier_heavy("What is MAX_TOOL_CALLS default?") is True
    assert is_identifier_heavy("How does CodeSentinel handle authentication?") is False
    assert is_identifier_heavy("According to README.md, why use a single agent?") is False


def test_v4_and_external_datasets_are_valid_and_leak_free():
    dev = load_eval_dataset(Path("eval/eval_dev_v4.json"))
    held = load_eval_dataset(Path("eval/eval_heldout_v4.json"))
    ext = load_eval_dataset(Path("eval/external_itsdangerous.json"))
    assert len(dev) >= 35
    assert len(held) >= 18
    assert len(ext) >= 15
    assert sum(s.source_type == "doc" for s in dev) >= 3
    assert sum(s.source_type == "doc" for s in held) >= 2
    assert sum(not s.is_answerable for s in dev) >= 5
    assert sum(not s.is_answerable for s in held) >= 3
    assert sum(not s.is_answerable for s in ext) >= 3
    leak = validate_no_split_leakage(dev, held)
    assert leak == {"duplicate_ids": [], "duplicate_questions": []}


# ── Abstention metrics ───────────────────────────────────────────────────────


def test_abstention_confusion_matrix_and_f1():
    records = [
        {"is_answerable": False, "answer": "Insufficient context: not found.", "confidence": "low"},  # TP
        {"is_answerable": False, "answer": "I could not verify Redis caching.", "confidence": "low"},  # TP
        {"is_answerable": False, "answer": "Configured in redis_cache.py line 10.", "confidence": "high"},  # FN
        {"is_answerable": True, "answer": "Defined in `app/config.py:47`.", "confidence": "high"},  # TN
        {"is_answerable": True, "answer": "Defined in `app/main.py:11`.", "confidence": "high"},  # TN
        {"is_answerable": True, "answer": "Insufficient context.", "confidence": "low"},  # FP
    ]
    m = compute_abstention_metrics(records)
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 2, 1, 1)
    assert m["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["false_refusal_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["hallucination_on_unanswerable_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_abstention_metrics_empty_input():
    m = compute_abstention_metrics([])
    assert m["total"] == 0
    assert m["accuracy"] is None
    assert m["f1"] is None
    assert is_abstention("", "high") is True


# ── Faithfulness evaluation ──────────────────────────────────────────────────


def test_faithfulness_empty_context_and_abstention_and_fallback_judge():
    def _judge(prompt: str) -> str:
        if "database.py" in prompt:
            return '{"total_claims": 2, "supported_claims": 0, "unsupported_claims": ["Implemented in database.py"]}'
        return '{"total_claims": 2, "supported_claims": 2, "unsupported_claims": []}'

    samples = [
        {
            "id": "f1",
            "question": "Where is JWT auth implemented?",
            "answer": "JWT auth is implemented in `database.py` using HS256.",
            "contexts": ["auth.py: def verify_jwt(token): ..."],
            "confidence": "high",
        },
        {
            "id": "f2",
            "question": "Where is JWT auth implemented?",
            "answer": "JWT verification is in `auth.py`.",
            "contexts": ["auth.py: def verify_jwt(token): ..."],
            "confidence": "high",
        },
        {
            "id": "f3",
            "question": "Where is Redis?",
            "answer": "Redis is configured in `redis.py`.",
            "contexts": [],
            "confidence": "high",
        },
        {
            "id": "f4",
            "question": "Where is Stripe?",
            "answer": "Insufficient context: Stripe is not implemented.",
            "contexts": [],
            "confidence": "low",
        },
    ]
    res = evaluate_faithfulness(samples, judge_llm=_StubLLM(_judge), use_ragas=False)
    by_id = {r["id"]: r for r in res["per_query"]}
    assert res["method"] == "llm_claim_judge"
    assert by_id["f1"]["score"] == 0.0
    assert by_id["f2"]["score"] == 1.0
    assert by_id["f3"]["score"] == 0.0
    assert by_id["f3"]["status"] == "empty_context"
    assert by_id["f4"]["score"] is None
    assert by_id["f4"]["status"] == "abstention"
    assert res["mean"] == pytest.approx(1 / 3, abs=1e-4)
    assert res["n_scored"] == 3


def test_faithfulness_api_error_not_silently_faked():
    def _boom(_prompt: str):
        raise RuntimeError("Judge API 503")

    res = evaluate_faithfulness(
        [{"id": "e1", "question": "Q?", "answer": "Defined in `a.py`.", "contexts": ["def foo(): pass"]}],
        judge_llm=_StubLLM(_boom),
        use_ragas=False,
    )
    assert res["mean"] is None
    assert res["n_scored"] == 0
    assert res["n_errored"] == 1
    assert res["per_query"][0]["status"] == "error"


def test_faithfulness_skipped_without_llm():
    res = evaluate_faithfulness(
        [{"id": "s1", "question": "Q?", "answer": "In `a.py`.", "contexts": ["ctx"]}],
        judge_llm=None,
    )
    assert res["method"] == "skipped_no_llm"
    assert res["mean"] is None


# ── Answer correctness evaluation ────────────────────────────────────────────


def test_answer_correctness_missing_gt_and_factual_f1():
    def _judge(prompt: str) -> str:
        if "wrong.py" in prompt:
            return '{"tp": 0, "fp": 2, "fn": 2, "reason": "wrong file and value"}'
        return '{"tp": 2, "fp": 0, "fn": 0, "reason": "exact match"}'

    samples = [
        {"id": "c1", "question": "Default BM25?", "answer": "Default is 0.25 in `app/config.py`.", "ground_truth": "BM25_WEIGHT=0.25 in app/config.py"},
        {"id": "c2", "question": "Default BM25?", "answer": "Default is 0.99 in `wrong.py`.", "ground_truth": "BM25_WEIGHT=0.25 in app/config.py"},
        {"id": "c3", "question": "No GT?", "answer": "Some answer.", "ground_truth": ""},
        {"id": "c4", "question": "Empty?", "answer": "", "ground_truth": "Expected value."},
    ]
    res = evaluate_answer_correctness(samples, judge_llm=_StubLLM(_judge), use_ragas=False)
    by_id = {r["id"]: r for r in res["per_query"]}
    assert by_id["c1"]["score"] == 1.0
    assert by_id["c2"]["score"] == 0.0
    assert by_id["c3"]["score"] is None
    assert by_id["c3"]["status"] == "missing_ground_truth"
    assert by_id["c4"]["score"] == 0.0
    assert res["mean"] == pytest.approx(1 / 3, abs=1e-4)


def test_answer_correctness_handles_ragas_batch_mock():
    fake_ragas = [
        {"score": 0.9, "method": "ragas", "status": "scored"},
        {"score": 0.5, "method": "ragas", "status": "scored"},
    ]
    with patch("eval.answer_metrics._try_ragas_batch", return_value=fake_ragas):
        res = evaluate_answer_correctness(
            [
                {"id": "r1", "question": "Q1", "answer": "A1", "ground_truth": "G1"},
                {"id": "r2", "question": "Q2", "answer": "A2", "ground_truth": "G2"},
            ],
            judge_llm=object(),
            use_ragas=True,
        )
    assert res["method"] == "ragas"
    assert res["mean"] == pytest.approx(0.7, abs=1e-4)


# ── Citation verification (deterministic + semantic separation) ──────────────


def test_citation_verification_format_existence_and_semantic_mismatch(tmp_path: Path):
    real_file = tmp_path / "app" / "config.py"
    real_file.parent.mkdir(parents=True)
    real_file.write_text("BM25_WEIGHT = 0.25\n", encoding="utf-8")

    # Deterministic check passes for app/config.py:1-5, fails for inverted range and missing file
    answer = (
        "**Answer:**\n"
        "Authentication uses HS256 JWT tokens in `app/config.py:1-5`.\n"
        "Bad range reference `app/config.py:20-5` and missing `app/ghost.py:1-2`.\n\n"
        "**Relevant locations:**\n"
        "- `app/config.py:1-5`"
    )
    metas = [{"source_type": "code", "file": "app/config.py", "start_line": 1, "end_line": 20}]
    texts = ["BM25_WEIGHT = 0.25\nVECTOR_WEIGHT = 0.75\n"]

    # Without LLM judge: semantic support MUST be None (never faked from file existence)
    det_only = verify_citations_eval(answer, metas, texts, repo_root=str(tmp_path), judge_llm=None)
    assert "app/config.py:1-5" in det_only["verified_citations"]
    assert det_only["invalid_citation_count"] >= 2
    assert det_only["format_issues"] == ["`app/config.py:20-5`"]
    assert "app/ghost.py" in det_only["nonexistent_files"]
    assert det_only["citation_support_rate"] is None
    assert det_only["semantic_status"] == "skipped_no_llm"

    # With LLM judge: valid file that does NOT support the JWT claim -> support_rate = 0.0!
    judge = _StubLLM(lambda _p: '{"supported": false, "reason": "Chunk only sets BM25_WEIGHT, not JWT."}')
    with_sem = verify_citations_eval(answer, metas, texts, repo_root=str(tmp_path), judge_llm=judge)
    assert with_sem["citation_validity_rate"] is not None and with_sem["citation_validity_rate"] > 0
    assert with_sem["citation_support_rate"] == 0.0
    assert with_sem["semantic_status"] == "scored"


def test_citation_verification_handles_empty_context_and_no_citations():
    hallucinated = verify_citations_eval("See `secret.py:1-5` for details.", [], [])
    assert hallucinated["invalid_citation_count"] == 1
    assert hallucinated["citation_validity_rate"] == 0.0

    abst = verify_citations_eval("Insufficient context: not found in repository.", [], [])
    assert abst["has_citations"] is False
    assert abst["citation_validity_rate"] is None
    assert abst["citation_coverage"] == 1.0

    agg = aggregate_citation_metrics([hallucinated, abst])
    assert agg["invalid_citation_count"] == 1
    assert agg["citation_validity_rate"] == 0.0


# ── Reporting & secret safety ────────────────────────────────────────────────


def test_write_reports_creates_json_csv_md_and_redacts_secrets(tmp_path: Path):
    meta = build_reproducibility_metadata(
        dataset_name="unit_test_ds",
        dataset_version="1.0.0",
        repo_url="https://github.com/example/repo",
        commit_sha="abc123",
        mode="retrieval",
        k=5,
    )
    assert "OPENAI_API_KEY" not in json.dumps(meta)
    report = {
        "metadata": meta,
        "strategies": [
            {
                "key": "vector_only",
                "name": "Vector-only",
                "retrieval": {"n_answerable": 1, "hit_at_k": 1.0, "recall_at_k": 1.0, "precision_at_k": 0.2, "mrr": 1.0, "ndcg_at_k": 1.0},
                "latency_ms": {"retrieval_avg": 50.0, "rerank_avg": 0.0, "end_to_end_avg": 52.0},
                "answer_quality": {
                    "faithfulness_mean": 0.9,
                    "answer_correctness_mean": 0.8,
                    "abstention": {"total": 2, "tp": 1, "tn": 1, "fp": 0, "fn": 0, "accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
                    "citations": {"citation_validity_rate": 1.0, "citation_support_rate": 0.9},
                },
                "per_query": [
                    {
                        "id": "q1",
                        "query_category": "function_lookup",
                        "source_type": "code",
                        "is_answerable": True,
                        "identifier_heavy": True,
                        "hit_at_k": 1.0,
                        "recall_at_k": 1.0,
                        "precision_at_k": 0.2,
                        "mrr": 1.0,
                        "ndcg_at_k": 1.0,
                        "retrieval_ms": 50.0,
                        "rerank_ms": 0.0,
                        "end_to_end_ms": 52.0,
                        "retrieved_files": ["app/main.py"],
                        "expected_sources": ["app/main.py"],
                        "error": "leaked sk-proj-" + "a" * 30,
                    }
                ],
            }
        ],
        "diagnostics": {
            "identifier_vs_conceptual": {
                "identifier_heavy": {"n": 1, "vector_mrr": 1.0, "vector_hit": 1.0},
            },
            "by_category": {"function_lookup": {"n": 1, "vector_mrr": 1.0}},
        },
        "errors": [],
        "notes": ["Unit test note."],
    }

    paths = write_reports(report, tmp_path, "sample_run")
    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert paths["markdown"].exists()

    json_text = paths["json"].read_text(encoding="utf-8")
    assert "sk-proj-" not in json_text
    assert "[REDACTED:openai_key]" in json_text

    with paths["csv"].open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["id"] == "q1"

    md = render_markdown_report(report)
    assert "## 1. Strategy Comparison" in md
    assert "## 4. Abstention Confusion Matrix" in md


def test_phase2_eval_e2e_fails_explicitly_when_local_llm_unreachable(tmp_path: Path):
    from eval.phase2_eval import _check_llm_endpoint_reachable

    ok, reason = _check_llm_endpoint_reachable("http://127.0.0.1:1/v1", timeout=0.5)
    assert ok is False
    assert "unreachable" in reason.lower()

