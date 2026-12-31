### Retrieval Ablation Summary (K=5, N=32 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.969 | 0.906 | 0.841 | 0.825 | 174 | n/a |
| Hybrid (fixed 0.4/0.6) | 0.969 | 0.906 | 0.794 | 0.799 | 132 | n/a |
| Hybrid + Intent routing | 0.750 | 0.688 | 0.641 | 0.630 | 129 | n/a |
| Hybrid + Intent + Rerank | 0.938 | 0.875 | 0.735 | 0.748 | 2919 | n/a |
