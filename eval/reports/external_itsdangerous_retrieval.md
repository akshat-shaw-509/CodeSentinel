# CodeSentinel Phase 2 Evaluation — external_itsdangerous

- **Dataset:** `external_itsdangerous` (version `1.0.0`)
- **Mode:** `retrieval` | **K:** `5` | **Timestamp (UTC):** `2026-12-31T14:13:57.321234+00:00`
- **Repository:** https://github.com/pallets/itsdangerous (`672971d66a2ef9f85151e53283113f33d642dabd`)
- **Embeddings:** `huggingface` / `google/embeddinggemma-300m`
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (enabled=`True`)
- **Chat/Judge LLM:** `qwen2.5-coder:3b`

## 1. Strategy Comparison (Retrieval + Answer Quality + Latency)

| Strategy | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Ret (ms) | Rerank (ms) | E2E (ms) | Faithfulness | Correctness | Abstention F1 | Cite Valid | Cite Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector-only | 1.000 | 0.941 | 0.214 | 0.905 | 0.894 | 135 | 0 | 135 | n/a | n/a | n/a | n/a | n/a |
| BM25-only | 1.000 | 0.917 | 0.200 | 0.875 | 0.857 | 5 | 0 | 5 | n/a | n/a | n/a | n/a | n/a |
| Hybrid (0.25/0.75) | 1.000 | 0.941 | 0.214 | 0.964 | 0.922 | 133 | 0 | 133 | n/a | n/a | n/a | n/a | n/a |
| Hybrid + Rerank (cap=15) | 1.000 | 0.917 | 0.200 | 0.943 | 0.908 | 140 | 2137 | 2277 | n/a | n/a | n/a | n/a | n/a |

## 2. BM25 vs Vector Diagnostic (Identifier-Heavy vs Conceptual Queries)

| Subset | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Vector Hit@5 | BM25 Hit@5 | Hybrid Hit@5 | Rerank Hit@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identifier_heavy | 7 | 0.905 | 0.929 | 0.929 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| conceptual_or_prose | 7 | 0.905 | 0.821 | 1.000 | 0.886 | 1.000 | 1.000 | 1.000 | 1.000 |

## 3. Retrieval Breakdown by Query Category

| Category | N | Vector MRR | BM25 MRR | Hybrid MRR | Hybrid+Rerank MRR | Hybrid+Rerank Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| `architecture` | 1 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 |
| `bug_analysis` | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `class_lookup` | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `code_explanation` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `comparison` | 1 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 |
| `configuration` | 2 | 0.667 | 0.625 | 1.000 | 0.600 | 0.750 |
| `cross_file_reasoning` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 |
| `dependency_tracing` | 1 | 0.333 | 1.000 | 0.500 | 1.000 | 1.000 |
| `documentation` | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `function_lookup` | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Notes & Limitations

- Timings include first-query cold warmup for whichever strategy executes first; compare warmed latencies across subsequent queries.
- Total indexed chunks in ChromaDB collection during run: 139.
