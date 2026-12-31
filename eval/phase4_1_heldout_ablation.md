### Retrieval Ablation Summary (K=5, N=16 answerable queries)

| Configuration | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 1.000 | 0.969 | 0.225 | 0.880 | 0.878 | 143 | n/a |
| BM25-only baseline | 0.938 | 0.875 | 0.200 | 0.705 | 0.715 | 3 | n/a |
| Hybrid (fixed 0.25/0.75) | 1.000 | 0.969 | 0.225 | 0.854 | 0.871 | 128 | n/a |
| Hybrid + Intent routing | 1.000 | 0.969 | 0.225 | 0.823 | 0.848 | 123 | n/a |
| Hybrid + Intent + Rerank | 1.000 | 1.000 | 0.238 | 0.938 | 0.946 | 2262 | n/a |
