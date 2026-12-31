### Retrieval Ablation Summary (K=5, N=32 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.938 | 0.875 | 0.819 | 0.803 | 142 | n/a |
| Hybrid (fixed 0.4/0.6) | 0.938 | 0.875 | 0.802 | 0.802 | 95 | n/a |
| Hybrid + Intent routing | 0.750 | 0.688 | 0.635 | 0.630 | 86 | n/a |
| Hybrid + Intent + Rerank | 0.938 | 0.875 | 0.741 | 0.752 | 3157 | n/a |
