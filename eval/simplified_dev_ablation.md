### Retrieval Ablation Summary (K=5, N=32 answerable queries)

| Configuration | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.969 | 0.906 | 0.200 | 0.878 | 0.854 | 696 | n/a |
| BM25-only baseline | 0.938 | 0.891 | 0.200 | 0.740 | 0.760 | 6 | n/a |
| Hybrid (0.25/0.75) | 0.969 | 0.906 | 0.200 | 0.829 | 0.821 | 146 | n/a |
| Hybrid + Rerank (cap=15) | 0.969 | 0.938 | 0.206 | 0.852 | 0.856 | 2715 | n/a |
