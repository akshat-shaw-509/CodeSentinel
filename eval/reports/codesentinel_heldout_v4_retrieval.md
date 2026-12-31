# CodeSentinel Phase 2 Evaluation — codesentinel_heldout_v4

- **Dataset:** `codesentinel_heldout_v4` (version `4.0.0`)
- **Mode:** `retrieval` | **K:** `5` | **Timestamp (UTC):** `2026-12-31T15:11:30.031966+00:00`
- **Commit SHA:** `36feb70c0e14f41e53214866e205b52e56fd3e41`
- **Embeddings:** `huggingface` / `google/embeddinggemma-300m`
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (enabled=`True`)
- **Chat/Judge LLM:** `qwen2.5-coder:3b`

## 1. Strategy Comparison (Retrieval + Answer Quality + Latency)

| Strategy | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Ret (ms) | Rerank (ms) | E2E (ms) | Faithfulness | Correctness | Abstention F1 | Cite Valid | Cite Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector-only | 0.944 | 0.917 | 0.211 | 0.838 | 0.836 | 1151 | 0 | 1151 | n/a | n/a | n/a | n/a | n/a |
| BM25-only | 0.889 | 0.833 | 0.189 | 0.764 | 0.751 | 61 | 0 | 61 | n/a | n/a | n/a | n/a | n/a |
| Hybrid (0.25/0.75) | 0.944 | 0.917 | 0.211 | 0.824 | 0.837 | 725 | 0 | 725 | n/a | n/a | n/a | n/a | n/a |
| Hybrid + Rerank (cap=15) | 0.944 | 0.944 | 0.222 | 0.889 | 0.897 | 795 | 13283 | 14079 | n/a | n/a | n/a | n/a | n/a |

## 2. BM25 vs Vector Diagnostic (Identifier-Heavy vs Conceptual Queries)

| Subset | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Vector Hit@5 | BM25 Hit@5 | Hybrid Hit@5 | Rerank Hit@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identifier_heavy | 8 | 0.719 | 0.719 | 0.729 | 0.812 | 0.875 | 1.000 | 0.875 | 0.875 |
| conceptual_or_prose | 10 | 0.933 | 0.800 | 0.900 | 0.950 | 1.000 | 0.800 | 1.000 | 1.000 |

## 3. Retrieval Breakdown by Query Category

| Category | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Hybrid+Rerank Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| `architecture` | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `bug_analysis` | 2 | 0.667 | 0.625 | 1.000 | 1.000 | 1.000 |
| `class_lookup` | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `code_explanation` | 2 | 1.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| `comparison` | 1 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| `configuration` | 3 | 0.417 | 0.167 | 0.444 | 0.333 | 0.667 |
| `cross_file_reasoning` | 2 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 |
| `dependency_tracing` | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `documentation` | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `function_lookup` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Notes & Limitations

- Timings include first-query cold warmup for whichever strategy executes first; compare warmed latencies across subsequent queries.
- Total indexed chunks in ChromaDB collection during run: 655.
