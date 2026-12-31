### Retrieval Ablation Summary (K=5, N=16 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.938 | 0.938 | 0.833 | 0.852 | 130 | n/a |
| Hybrid (fixed 0.4/0.6) | 0.938 | 0.938 | 0.771 | 0.809 | 151 | n/a |
| Hybrid + Intent routing | 0.938 | 0.938 | 0.734 | 0.777 | 151 | n/a |
| Hybrid + Intent + Rerank | 0.938 | 0.938 | 0.786 | 0.812 | 1531 | n/a |
