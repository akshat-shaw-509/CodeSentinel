"""
Phase 2 End-to-End Answer Quality, Abstention, and Citation Evaluation.

Metrics implemented:
1. **Faithfulness** — Measures whether claims in the generated answer are
   supported by retrieved contexts (prefers RAGAS ``Faithfulness`` when
   compatible and available; otherwise falls back transparently to a
   claim-decomposition LLM judge tagged with ``method="llm_claim_judge"``).
2. **Answer Correctness** — Measures factual correctness of the generated
   answer against the reference ``ground_truth`` (prefers RAGAS
   ``AnswerCorrectness``; otherwise uses a transparent factual-claim
   precision/recall/F1 LLM judge, never bare cosine similarity).
3. **Abstention Metrics** — Full confusion matrix (TP, TN, FP, FN) plus
   Accuracy, Precision, Recall, F1-score, false-refusal rate, and
   hallucination-on-unanswerable rate.
4. **Citation Verification** — Clearly separates:
   - *Deterministic validation*: citation format validity, file existence,
     retrieved-context correspondence (reusing ``app.guardrails``), and
     sentence-level citation coverage.
   - *Semantic support evaluation*: optional LLM judge verifying whether
     the cited chunk text actually supports the associated answer claim.
     When no LLM judge is available, ``citation_support_rate`` is ``None``
     (never falsely inferred from filename existence).
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.guardrails import (
    _CITATION_PATTERN,
    check_citation_completeness,
    extract_tool_evidence,
    verify_citations,
)

# ── Shared JSON / abstention helpers ─────────────────────────────────────────

_ABSTENTION_MARKERS = (
    "insufficient context",
    "no content was retrieved",
    "could not verify",
    "not found in",
    "does not contain",
    "does not implement",
    "cannot determine",
    "not mentioned in the provided",
    "not implemented in this repository",
)

# Detects malformed inline file citations such as inverted ranges or line 0
_MALFORMED_LINE_RANGE_RE = re.compile(
    r"`[^`\n]+\.(?:py|js|ts|tsx|jsx|go|rs|java|c|cpp|h|rb|sh|md|txt|pdf|docx|yml|yaml|toml|json|sql):(\d+)(?:\s*[–\-—]\s*(\d+))?`",
    re.IGNORECASE,
)


def is_abstention(answer: str, confidence: str = "") -> bool:
    """Return True if the system abstained instead of providing a grounded answer."""
    if (confidence or "").strip().lower() == "low":
        return True
    lowered = (answer or "").strip().lower()
    if not lowered:
        return True
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def _extract_json_object(raw: str) -> Dict[str, Any]:
    """Parse a JSON object from raw LLM output (handles fenced markdown blocks)."""
    text = (raw or "").strip()
    if text.startswith("```"):
        m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
        if m:
            text = m.group(1).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    idx = text.find("{")
    if idx != -1:
        obj, _ = json.JSONDecoder().raw_decode(text[idx:])
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM judge did not return a valid JSON object.")


def _invoke_judge(judge_llm: Any, prompt: str) -> str:
    """Invoke a LangChain-compatible LLM or callable stub cleanly."""
    if hasattr(judge_llm, "invoke"):
        resp = judge_llm.invoke(prompt)
        content = resp.content if hasattr(resp, "content") else resp
        if isinstance(content, list):
            return "\n".join(
                item["text"] if isinstance(item, dict) and "text" in item else str(item)
                for item in content
            )
        return str(content)
    if callable(judge_llm):
        return str(judge_llm(prompt))
    raise TypeError("judge_llm must expose .invoke(prompt) or be callable.")


def _safe_mean(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None and not isinstance(v, bool) and math.isfinite(float(v))]
    return round(statistics.fmean(valid), 4) if valid else None


# ── C. Abstention Metrics ────────────────────────────────────────────────────


def compute_abstention_metrics(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute full confusion matrix and classification metrics for abstention.

    Class definition (positive class = *should abstain* / unanswerable query):
    - ``tp``: unanswerable query & system abstained (correct refusal)
    - ``fn``: unanswerable query & system answered (hallucination / missed abstention)
    - ``tn``: answerable query & system answered (correct grounded answer)
    - ``fp``: answerable query & system abstained (false refusal / over-abstention)
    """
    tp = tn = fp = fn = 0
    for rec in records:
        answerable = bool(
            rec["is_answerable"] if "is_answerable" in rec else rec.get("answerable", True)
        )
        did_abstain = bool(
            rec["abstained"]
            if "abstained" in rec and rec["abstained"] is not None
            else is_abstention(rec.get("answer", ""), rec.get("confidence", ""))
        )
        if not answerable and did_abstain:
            tp += 1
        elif not answerable and not did_abstain:
            fn += 1
        elif answerable and not did_abstain:
            tn += 1
        else:
            fp += 1

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else None
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    elif precision == 0.0 and recall == 0.0:
        f1 = 0.0
    else:
        f1 = None

    false_refusal_rate = fp / (tn + fp) if (tn + fp) else None
    hallucination_rate = fn / (tp + fn) if (tp + fn) else None

    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4) if accuracy is not None else None,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "false_refusal_rate": round(false_refusal_rate, 4) if false_refusal_rate is not None else None,
        "hallucination_on_unanswerable_rate": (
            round(hallucination_rate, 4) if hallucination_rate is not None else None
        ),
    }


# ── D. Citation Verification (Deterministic + Semantic Support) ──────────────


def _find_format_issues(answer: str) -> List[str]:
    """Detect syntactically malformed line-range citations (line 0, inverted ranges)."""
    issues: List[str] = []
    for match in _MALFORMED_LINE_RANGE_RE.finditer(answer or ""):
        start_s, end_s = match.group(1), match.group(2)
        start = int(start_s)
        end = int(end_s) if end_s else start
        if start < 1 or end < start:
            issues.append(match.group(0))
    return issues


def _extract_claim_citation_pairs(answer: str) -> List[Tuple[str, str]]:
    """Pair each answer sentence with the file citation(s) appearing in it."""
    ans_match = re.search(
        r"\*\*Answer:\*\*\s*(.*?)(?:\*\*Relevant locations:\*\*|\*\*Confidence:\*\*|\Z)",
        answer or "",
        re.DOTALL | re.IGNORECASE,
    )
    body = (ans_match.group(1) if ans_match else (answer or "")).strip()
    pairs: List[Tuple[str, str]] = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", body):
        sent = sent.strip()
        if len(sent) < 20:
            continue
        for match in _CITATION_PATTERN.finditer(sent):
            pairs.append((sent, match.group(1)))
    return pairs


def _matching_chunk_text(
    cited_path: str,
    chunk_metas: Sequence[dict],
    chunk_texts: Sequence[str],
) -> str:
    norm_cited = cited_path.replace("\\", "/").removeprefix("./").lower()
    matched: List[str] = []
    for meta, text in zip(chunk_metas, chunk_texts):
        if not isinstance(meta, dict):
            continue
        raw_file = str(meta.get("file") or meta.get("filename") or "").replace("\\", "/").removeprefix("./").lower()
        if not raw_file:
            continue
        if raw_file == norm_cited or raw_file.endswith("/" + norm_cited):
            matched.append(text[:1500])
    return "\n---\n".join(matched)[:3000]


def verify_citations_eval(
    answer: str,
    retrieved_chunks_meta: Sequence[dict],
    retrieved_chunks_text: Sequence[str] = (),
    *,
    tool_context: str = "",
    repo_root: Optional[str] = None,
    judge_llm: Any = None,
) -> Dict[str, Any]:
    """
    Evaluate citation quality with a strict separation between:
    - **Deterministic validation**: format validity, file existence on disk
      (when ``repo_root`` is provided), retrieved-context matching via
      ``app.guardrails.verify_citations``, and citation coverage via
      ``app.guardrails.check_citation_completeness``.
    - **Semantic support evaluation**: optional LLM judge assessing whether
      the cited source text actually supports the claim sentence.
      Returns ``citation_support_rate=None`` when no judge LLM is provided.
    """
    if not answer or not answer.strip():
        return {
            "has_citations": False,
            "is_abstention": True,
            "format_issues": [],
            "nonexistent_files": [],
            "verified_citations": [],
            "invalid_citations": [],
            "invalid_citation_count": 0,
            "citation_validity_rate": None,
            "citation_coverage": None,
            "uncited_claims": [],
            "citation_support_rate": None,
            "semantic_status": "skipped_empty_answer",
            "semantic_verdicts": [],
        }

    abst = is_abstention(answer)
    tool_evidence = extract_tool_evidence(tool_context) if tool_context else []
    format_issues = _find_format_issues(answer)
    # Use a normalized copy of answer check without modifying app guardrails
    det = verify_citations(
        answer,
        retrieved_chunks_meta,
        tool_evidence=tool_evidence,
        repo_root=repo_root,
    )
    completeness = check_citation_completeness(answer)

    # Also catch raw citations when retrieved_chunks_meta is empty!
    # Note: app.guardrails.verify_citations returns empty lists when metas is empty,
    # so for evaluation we explicitly flag cited files against an empty context as invalid.
    raw_cites = list(dict.fromkeys(m.group(1) for m in _CITATION_PATTERN.finditer(answer)))
    verified = list(det.get("verified") or [])
    invalid = list(det.get("unverified") or [])
    if not retrieved_chunks_meta and not tool_evidence and raw_cites:
        invalid = list(dict.fromkeys(invalid + raw_cites))

    # Existence check against repo_root when available
    nonexistent_files: List[str] = []
    if repo_root and raw_cites:
        root_real = os.path.realpath(repo_root)
        for cited in raw_cites:
            clean = cited.replace("\\", "/").removeprefix("./")
            if os.path.isabs(clean):
                if not os.path.exists(clean):
                    nonexistent_files.append(cited)
            else:
                candidate = os.path.realpath(os.path.join(root_real, clean))
                if not candidate.startswith(root_real) or not os.path.exists(candidate):
                    nonexistent_files.append(cited)

    # Include malformed line-range issues in invalid list if not already counted
    for bad in format_issues:
        stripped = bad.strip("`")
        if stripped not in invalid:
            invalid.append(stripped)

    total_cites = len(verified) + len(invalid)
    has_citations = total_cites > 0 or bool(raw_cites)
    if abst and not has_citations:
        validity_rate: Optional[float] = None
        coverage: Optional[float] = 1.0
    elif not has_citations:
        validity_rate = None
        coverage = float(completeness.get("coverage", 0.0))
    else:
        validity_rate = round(len(verified) / total_cites, 4) if total_cites else 0.0
        coverage = float(completeness.get("coverage", 0.0))

    # Semantic support evaluation (STRICTLY separate from deterministic checks!)
    semantic_verdicts: List[Dict[str, Any]] = []
    support_rate: Optional[float] = None
    semantic_status = "skipped_no_llm"

    if abst and not has_citations:
        semantic_status = "not_applicable_abstention"
    elif not verified:
        semantic_status = "no_valid_citations" if has_citations else "no_citations"
        if has_citations:
            support_rate = 0.0
    elif judge_llm is not None:
        pairs = _extract_claim_citation_pairs(answer)
        if not pairs:
            semantic_status = "no_claim_citation_pairs"
        else:
            semantic_status = "scored"
            supported_count = 0
            evaluated_count = 0
            for claim_sent, cited_file in pairs[:8]:
                chunk_text = _matching_chunk_text(cited_file, retrieved_chunks_meta, retrieved_chunks_text)
                if not chunk_text:
                    semantic_verdicts.append({
                        "file": cited_file,
                        "claim": claim_sent[:160],
                        "verdict": "unsupported",
                        "reason": "Cited file not matched in retrieved chunk text.",
                    })
                    evaluated_count += 1
                    continue
                prompt = (
                    "You are verifying whether a code/doc citation genuinely supports a claim.\n"
                    f"Claim sentence:\n{claim_sent}\n\n"
                    f"Cited source ({cited_file}) content:\n{chunk_text}\n\n"
                    'Reply ONLY with a JSON object: {"supported": true|false, "reason": "<brief>"}.'
                )
                try:
                    raw_resp = _invoke_judge(judge_llm, prompt)
                    parsed = _extract_json_object(raw_resp)
                    ok = bool(parsed.get("supported", False))
                    if ok:
                        supported_count += 1
                    evaluated_count += 1
                    semantic_verdicts.append({
                        "file": cited_file,
                        "claim": claim_sent[:160],
                        "verdict": "supported" if ok else "unsupported",
                        "reason": str(parsed.get("reason", ""))[:200],
                    })
                except Exception as exc:
                    semantic_status = "partial_error"
                    semantic_verdicts.append({
                        "file": cited_file,
                        "claim": claim_sent[:160],
                        "verdict": "error",
                        "reason": str(exc)[:200],
                    })
            if evaluated_count > 0:
                support_rate = round(supported_count / evaluated_count, 4)

    return {
        "has_citations": has_citations,
        "is_abstention": abst,
        "format_issues": format_issues,
        "nonexistent_files": nonexistent_files,
        "verified_citations": verified,
        "invalid_citations": invalid,
        "invalid_citation_count": len(invalid),
        "citation_validity_rate": validity_rate,
        "citation_coverage": round(coverage, 4) if coverage is not None else None,
        "uncited_claims": list(completeness.get("uncited_claims") or []),
        "citation_support_rate": support_rate,
        "semantic_status": semantic_status,
        "semantic_verdicts": semantic_verdicts,
    }


def aggregate_citation_metrics(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    validity_vals = [x["citation_validity_rate"] for x in items if x.get("citation_validity_rate") is not None]
    coverage_vals = [x["citation_coverage"] for x in items if x.get("citation_coverage") is not None]
    support_vals = [x["citation_support_rate"] for x in items if x.get("citation_support_rate") is not None]
    return {
        "citation_validity_rate": _safe_mean(validity_vals),
        "citation_coverage": _safe_mean(coverage_vals),
        "citation_support_rate": _safe_mean(support_vals),
        "invalid_citation_count": sum(int(x.get("invalid_citation_count", 0)) for x in items),
        "nonexistent_file_count": sum(len(x.get("nonexistent_files") or []) for x in items),
        "format_issue_count": sum(len(x.get("format_issues") or []) for x in items),
        "n_with_citations": len(validity_vals),
        "n_semantic_scored": len(support_vals),
    }


# ── A. Faithfulness & B. Answer Correctness ──────────────────────────────────


def _llm_judge_faithfulness_one(
    question: str,
    answer: str,
    contexts: Sequence[str],
    judge_llm: Any,
) -> Dict[str, Any]:
    """
    Transparent claim-level faithfulness judge:
    Decomposes the answer into atomic factual claims and checks each against
    ONLY the retrieved contexts. Score = supported_claims / total_claims.
    """
    if not answer or not answer.strip():
        return {"score": None, "method": "llm_claim_judge", "status": "empty_answer", "unsupported_claims": []}
    if is_abstention(answer):
        return {"score": None, "method": "llm_claim_judge", "status": "abstention", "unsupported_claims": []}
    non_empty_ctx = [c.strip() for c in (contexts or []) if isinstance(c, str) and c.strip()]
    if not non_empty_ctx:
        return {
            "score": 0.0,
            "method": "llm_claim_judge",
            "status": "empty_context",
            "unsupported_claims": ["Answer made claims with no retrieved context."],
        }

    joined_ctx = "\n\n---\n\n".join(c[:1800] for c in non_empty_ctx[:6])
    prompt = (
        "You are a strict RAG faithfulness evaluator.\n"
        "Break the generated answer into atomic factual claims (file names, functions, "
        "behavior, defaults, numbers). Mark each claim as supported ONLY if it is directly "
        "entailed by the retrieved context below. Do NOT use outside knowledge.\n\n"
        f"Question:\n{question}\n\n"
        f"Retrieved Context:\n{joined_ctx}\n\n"
        f"Generated Answer:\n{answer}\n\n"
        'Reply ONLY with JSON: {"total_claims": <int>, "supported_claims": <int>, '
        '"unsupported_claims": ["..."]}.'
    )
    try:
        raw = _invoke_judge(judge_llm, prompt)
        parsed = _extract_json_object(raw)
        total = max(0, int(parsed.get("total_claims", 0)))
        supported = max(0, min(total, int(parsed.get("supported_claims", 0))))
        unsupported = [str(x)[:160] for x in (parsed.get("unsupported_claims") or []) if x]
        if total == 0:
            return {"score": None, "method": "llm_claim_judge", "status": "no_claims", "unsupported_claims": []}
        return {
            "score": round(supported / total, 4),
            "method": "llm_claim_judge",
            "status": "scored",
            "total_claims": total,
            "supported_claims": supported,
            "unsupported_claims": unsupported,
        }
    except Exception as exc:
        return {
            "score": None,
            "method": "llm_claim_judge",
            "status": "error",
            "error": str(exc)[:240],
            "unsupported_claims": [],
        }


def _llm_judge_correctness_one(
    question: str,
    answer: str,
    ground_truth: str,
    judge_llm: Any,
) -> Dict[str, Any]:
    """
    Transparent factual answer-correctness judge (NOT cosine similarity alone):
    Evaluates TP (facts matching ground truth), FP (incorrect/contradictory facts),
    and FN (required ground-truth facts omitted) to compute factual F1.
    """
    if not ground_truth or not ground_truth.strip():
        return {"score": None, "method": "llm_factual_f1", "status": "missing_ground_truth"}
    if not answer or not answer.strip():
        return {"score": 0.0, "method": "llm_factual_f1", "status": "empty_answer"}

    prompt = (
        "You are a strict RAG factual correctness evaluator.\n"
        "Compare the generated answer against the verified ground-truth reference answer.\n"
        "Count:\n"
        "- tp: key facts in ground_truth that are accurately stated in generated answer\n"
        "- fp: factual claims in generated answer that contradict or are wrong relative to ground_truth\n"
        "- fn: key facts in ground_truth that are missing from generated answer\n"
        "Do NOT award points for fluency or vague similarity if key facts/files/values are wrong.\n\n"
        f"Question:\n{question}\n\n"
        f"Ground Truth:\n{ground_truth}\n\n"
        f"Generated Answer:\n{answer}\n\n"
        'Reply ONLY with JSON: {"tp": <int>, "fp": <int>, "fn": <int>, "reason": "<brief>"}.'
    )
    try:
        raw = _invoke_judge(judge_llm, prompt)
        parsed = _extract_json_object(raw)
        tp = max(0, int(parsed.get("tp", 0)))
        fp = max(0, int(parsed.get("fp", 0)))
        fn = max(0, int(parsed.get("fn", 0)))
        denom = 2 * tp + fp + fn
        score = round((2 * tp) / denom, 4) if denom > 0 else 0.0
        return {
            "score": score,
            "method": "llm_factual_f1",
            "status": "scored",
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "reason": str(parsed.get("reason", ""))[:200],
        }
    except Exception as exc:
        return {
            "score": None,
            "method": "llm_factual_f1",
            "status": "error",
            "error": str(exc)[:240],
        }


def _try_ragas_batch(
    samples: Sequence[Dict[str, Any]],
    metric_name: str,
    judge_llm: Any,
    judge_embeddings: Any = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Attempt scoring with ``ragas`` (supports 0.4.x column names:
    ``user_input``, ``response``, ``retrieved_contexts``, ``reference``).
    Returns ``None`` if ragas is unavailable or incompatible so caller can
    fall back explicitly and transparently.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_correctness, faithfulness
    except ImportError:
        return None

    metric = faithfulness if metric_name == "faithfulness" else answer_correctness
    rows = []
    for s in samples:
        rows.append({
            "user_input": s.get("question", ""),
            "response": s.get("answer", ""),
            "retrieved_contexts": [str(c) for c in (s.get("contexts") or []) if str(c).strip()],
            "reference": s.get("ground_truth", ""),
        })
    try:
        ds = Dataset.from_list(rows)
        kwargs: Dict[str, Any] = {"metrics": [metric], "llm": judge_llm, "show_progress": False}
        if metric_name == "answer_correctness" and judge_embeddings is not None:
            kwargs["embeddings"] = judge_embeddings
        result = evaluate(ds, **kwargs)
        df = result.to_pandas()
        col = metric_name if metric_name in df.columns else df.columns[-1]
        out: List[Dict[str, Any]] = []
        for val in df[col].tolist():
            if val is None or (isinstance(val, float) and not math.isfinite(val)):
                out.append({"score": None, "method": "ragas", "status": "nan_score"})
            else:
                out.append({"score": round(float(val), 4), "method": "ragas", "status": "scored"})
        return out
    except Exception:
        return None


def evaluate_faithfulness(
    samples: Sequence[Dict[str, Any]],
    *,
    judge_llm: Any = None,
    use_ragas: bool = True,
) -> Dict[str, Any]:
    """
    Score faithfulness per sample and aggregate cleanly.

    Never fabricates a score when ``judge_llm`` is unavailable or raises an error.
    """
    if not samples:
        return {"mean": None, "method": "none", "n_scored": 0, "n_errored": 0, "per_query": []}
    if judge_llm is None:
        return {
            "mean": None,
            "method": "skipped_no_llm",
            "n_scored": 0,
            "n_errored": 0,
            "per_query": [
                {"id": s.get("id"), "score": None, "method": "skipped_no_llm", "status": "skipped_no_llm"}
                for s in samples
            ],
        }

    # Pre-handle empty context and abstentions deterministically before calling LLM/RAGAS
    per_query: List[Optional[Dict[str, Any]]] = [None] * len(samples)
    llm_indices: List[int] = []
    llm_inputs: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        ans = str(s.get("answer") or "")
        ctxs = [c for c in (s.get("contexts") or []) if isinstance(c, str) and c.strip()]
        if not ans.strip():
            per_query[idx] = {"id": s.get("id"), "score": None, "method": "deterministic", "status": "empty_answer"}
        elif is_abstention(ans, s.get("confidence", "")):
            per_query[idx] = {"id": s.get("id"), "score": None, "method": "deterministic", "status": "abstention"}
        elif not ctxs:
            per_query[idx] = {
                "id": s.get("id"),
                "score": 0.0,
                "method": "deterministic",
                "status": "empty_context",
                "unsupported_claims": ["Answer made claims with empty retrieved context."],
            }
        else:
            llm_indices.append(idx)
            llm_inputs.append(s)

    method_used = "deterministic"
    if llm_inputs:
        ragas_res = _try_ragas_batch(llm_inputs, "faithfulness", judge_llm) if use_ragas else None
        if ragas_res is not None:
            method_used = "ragas"
            for idx, r in zip(llm_indices, ragas_res):
                per_query[idx] = {"id": samples[idx].get("id"), **r}
        else:
            method_used = "llm_claim_judge"
            for idx, s in zip(llm_indices, llm_inputs):
                r = _llm_judge_faithfulness_one(
                    s.get("question", ""), s.get("answer", ""), s.get("contexts") or [], judge_llm
                )
                per_query[idx] = {"id": s.get("id"), **r}

    final_rows = [r for r in per_query if r is not None]
    scores = [r["score"] for r in final_rows if r.get("score") is not None]
    errored = sum(1 for r in final_rows if r.get("status") == "error")
    return {
        "mean": _safe_mean(scores),
        "method": method_used,
        "n_scored": len(scores),
        "n_errored": errored,
        "per_query": final_rows,
    }


def evaluate_answer_correctness(
    samples: Sequence[Dict[str, Any]],
    *,
    judge_llm: Any = None,
    judge_embeddings: Any = None,
    use_ragas: bool = True,
) -> Dict[str, Any]:
    """
    Score factual answer correctness against ``ground_truth`` per sample.

    Explicitly separates missing ground truth and API errors from numeric scores.
    """
    if not samples:
        return {"mean": None, "method": "none", "n_scored": 0, "n_errored": 0, "per_query": []}
    if judge_llm is None:
        return {
            "mean": None,
            "method": "skipped_no_llm",
            "n_scored": 0,
            "n_errored": 0,
            "per_query": [
                {"id": s.get("id"), "score": None, "method": "skipped_no_llm", "status": "skipped_no_llm"}
                for s in samples
            ],
        }

    per_query: List[Optional[Dict[str, Any]]] = [None] * len(samples)
    llm_indices: List[int] = []
    llm_inputs: List[Dict[str, Any]] = []
    for idx, s in enumerate(samples):
        gt = str(s.get("ground_truth") or "").strip()
        ans = str(s.get("answer") or "").strip()
        if not gt:
            per_query[idx] = {
                "id": s.get("id"),
                "score": None,
                "method": "deterministic",
                "status": "missing_ground_truth",
            }
        elif not ans:
            per_query[idx] = {
                "id": s.get("id"),
                "score": 0.0,
                "method": "deterministic",
                "status": "empty_answer",
            }
        else:
            llm_indices.append(idx)
            llm_inputs.append(s)

    method_used = "deterministic"
    if llm_inputs:
        ragas_res = (
            _try_ragas_batch(llm_inputs, "answer_correctness", judge_llm, judge_embeddings)
            if use_ragas
            else None
        )
        if ragas_res is not None:
            method_used = "ragas"
            for idx, r in zip(llm_indices, ragas_res):
                per_query[idx] = {"id": samples[idx].get("id"), **r}
        else:
            method_used = "llm_factual_f1"
            for idx, s in zip(llm_indices, llm_inputs):
                r = _llm_judge_correctness_one(
                    s.get("question", ""), s.get("answer", ""), s.get("ground_truth", ""), judge_llm
                )
                per_query[idx] = {"id": s.get("id"), **r}

    final_rows = [r for r in per_query if r is not None]
    scores = [r["score"] for r in final_rows if r.get("score") is not None]
    errored = sum(1 for r in final_rows if r.get("status") == "error")
    return {
        "mean": _safe_mean(scores),
        "method": method_used,
        "n_scored": len(scores),
        "n_errored": errored,
        "per_query": final_rows,
    }
