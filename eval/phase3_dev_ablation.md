### Retrieval Ablation Summary (K=5, N=32 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 1.000 | 0.938 | 0.846 | 0.846 | 161 | n/a |
| Hybrid (fixed 0.4/0.6) | 1.000 | 0.938 | 0.818 | 0.820 | 168 | n/a |
| Hybrid + Intent routing | 1.000 | 0.938 | 0.799 | 0.807 | 153 | n/a |
| Hybrid + Intent + Rerank | 0.938 | 0.891 | 0.769 | 0.785 | 1794 | n/a |
