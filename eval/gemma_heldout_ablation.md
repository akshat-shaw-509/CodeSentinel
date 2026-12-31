### Retrieval Ablation Summary (K=5, N=16 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.875 | 0.875 | 0.802 | 0.811 | 120 | n/a |
| Hybrid (fixed 0.4/0.6) | 0.875 | 0.875 | 0.682 | 0.721 | 134 | n/a |
| Hybrid + Intent routing | 0.688 | 0.688 | 0.533 | 0.562 | 131 | n/a |
| Hybrid + Intent + Rerank | 0.875 | 0.875 | 0.677 | 0.725 | 2613 | n/a |
