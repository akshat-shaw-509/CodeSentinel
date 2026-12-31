### Retrieval Ablation Summary (K=5, N=16 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.875 | 0.875 | 0.740 | 0.775 | 59 | n/a |
| Hybrid (fixed 0.4/0.6) | 0.875 | 0.875 | 0.682 | 0.731 | 83 | n/a |
| Hybrid + Intent routing | 0.688 | 0.688 | 0.528 | 0.567 | 73 | n/a |
| Hybrid + Intent + Rerank | 0.938 | 0.938 | 0.690 | 0.749 | 2770 | n/a |
