### Retrieval Ablation Summary (K=5, N=16 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.875 | 0.875 | 0.802 | 0.811 | 138 | n/a |
| Hybrid (fixed 0.4/0.6) | 0.875 | 0.875 | 0.766 | 0.788 | 168 | n/a |
| Hybrid + Intent routing | 0.875 | 0.875 | 0.700 | 0.739 | 158 | n/a |
| Hybrid + Intent + Rerank | 0.875 | 0.875 | 0.677 | 0.725 | 1839 | n/a |
