### Retrieval Ablation Summary (K=5, N=32 answerable queries)

| Configuration | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.969 | 0.906 | 0.200 | 0.878 | 0.854 | 821 | n/a |
| BM25-only baseline | 0.938 | 0.891 | 0.200 | 0.740 | 0.760 | 7 | n/a |
| Hybrid (fixed 0.25/0.75) | 0.969 | 0.906 | 0.200 | 0.829 | 0.821 | 168 | n/a |
| Hybrid + Intent routing | 0.969 | 0.906 | 0.200 | 0.824 | 0.817 | 140 | n/a |
| Hybrid + Intent + Rerank | 0.969 | 0.938 | 0.206 | 0.852 | 0.856 | 2306 | n/a |
