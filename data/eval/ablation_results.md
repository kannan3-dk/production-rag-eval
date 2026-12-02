# RAG Ablation Study Results

| Configuration    |   Recall@5 (%) |   MRR@5 (%) |   Faithfulness (%) |   Refusal Acc (%) |   Avg Latency (ms) |
|:-----------------|---------------:|------------:|-------------------:|------------------:|-------------------:|
| dense_only       |             85 |        72.1 |                 40 |               100 |               3718 |
| sparse_only      |             95 |        88.8 |                 55 |               100 |               2286 |
| hybrid_no_rerank |             90 |        77.5 |                 55 |               100 |               2492 |
| hybrid_rerank    |             90 |        85   |                 50 |               100 |               4303 |