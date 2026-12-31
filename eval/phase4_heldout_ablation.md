### Retrieval Ablation Summary (K=5, N=16 answerable queries)

| Configuration | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 1.000 | 0.969 | 0.225 | 0.880 | 0.878 | 131 | n/a |
| BM25-only baseline | 0.938 | 0.875 | 0.200 | 0.705 | 0.715 | 3 | n/a |
| Hybrid (fixed 0.4/0.6) | 1.000 | 0.969 | 0.225 | 0.854 | 0.871 | 136 | n/a |
| Hybrid + Intent routing | 1.000 | 0.969 | 0.225 | 0.792 | 0.825 | 127 | n/a |
| Hybrid + Intent + Rerank | 1.000 | 1.000 | 0.238 | 0.938 | 0.946 | 3539 | n/a |
