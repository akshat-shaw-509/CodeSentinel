# CodeSentinel Phase 2 Evaluation — codesentinel_dev_v4

- **Dataset:** `codesentinel_dev_v4` (version `4.0.0`)
- **Mode:** `retrieval` | **K:** `5` | **Timestamp (UTC):** `2026-12-31T15:05:34.508885+00:00`
- **Commit SHA:** `36feb70c0e14f41e53214866e205b52e56fd3e41`
- **Embeddings:** `huggingface` / `google/embeddinggemma-300m`
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (enabled=`True`)
- **Chat/Judge LLM:** `qwen2.5-coder:3b`

## 1. Strategy Comparison (Retrieval + Answer Quality + Latency)

| Strategy | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Ret (ms) | Rerank (ms) | E2E (ms) | Faithfulness | Correctness | Abstention F1 | Cite Valid | Cite Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector-only | 0.971 | 0.914 | 0.200 | 0.821 | 0.823 | 390 | 0 | 391 | n/a | n/a | n/a | n/a | n/a |
| BM25-only | 0.886 | 0.843 | 0.183 | 0.717 | 0.733 | 19 | 0 | 19 | n/a | n/a | n/a | n/a | n/a |
| Hybrid (0.25/0.75) | 0.971 | 0.914 | 0.200 | 0.809 | 0.813 | 432 | 0 | 432 | n/a | n/a | n/a | n/a | n/a |
| Hybrid + Rerank (cap=15) | 0.971 | 0.929 | 0.206 | 0.879 | 0.870 | 608 | 10410 | 11018 | n/a | n/a | n/a | n/a | n/a |

## 2. BM25 vs Vector Diagnostic (Identifier-Heavy vs Conceptual Queries)

| Subset | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Vector Hit@5 | BM25 Hit@5 | Hybrid Hit@5 | Rerank Hit@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identifier_heavy | 28 | 0.777 | 0.717 | 0.780 | 0.866 | 0.964 | 0.929 | 0.964 | 0.964 |
| conceptual_or_prose | 7 | 1.000 | 0.714 | 0.929 | 0.929 | 1.000 | 0.714 | 1.000 | 1.000 |

## 3. Retrieval Breakdown by Query Category

| Category | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Hybrid+Rerank Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| `architecture` | 4 | 0.875 | 0.458 | 0.750 | 0.875 | 1.000 |
| `bug_analysis` | 3 | 0.833 | 0.222 | 1.000 | 1.000 | 0.833 |
| `class_lookup` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `code_explanation` | 3 | 1.000 | 0.750 | 1.000 | 0.583 | 0.833 |
| `comparison` | 3 | 0.611 | 0.667 | 0.611 | 0.833 | 1.000 |
| `configuration` | 7 | 0.750 | 0.857 | 0.786 | 0.857 | 0.857 |
| `cross_file_reasoning` | 3 | 0.611 | 1.000 | 0.667 | 1.000 | 0.833 |
| `dependency_tracing` | 2 | 0.667 | 1.000 | 0.750 | 0.750 | 1.000 |
| `documentation` | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `function_lookup` | 4 | 0.875 | 0.333 | 0.625 | 0.875 | 1.000 |

## Notes & Limitations

- Timings include first-query cold warmup for whichever strategy executes first; compare warmed latencies across subsequent queries.
- Total indexed chunks in ChromaDB collection during run: 655.
