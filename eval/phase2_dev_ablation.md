### Retrieval Ablation Summary (K=5, N=32 answerable queries)

| Configuration | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency (ms) | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|
| Vector-only baseline | 0.969 | 0.906 | 0.841 | 0.825 | 640 | n/a |
| Hybrid (fixed 0.4/0.6) | 0.969 | 0.906 | 0.792 | 0.788 | 153 | n/a |
| Hybrid + Intent routing | 0.969 | 0.906 | 0.792 | 0.788 | 148 | n/a |
| Hybrid + Intent + Rerank | 0.938 | 0.891 | 0.737 | 0.756 | 1925 | n/a |
