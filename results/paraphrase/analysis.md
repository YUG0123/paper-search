# Analysis (200 queries)

## Is the difference real? (paired bootstrap, 95% interval)

| Comparison | Metric | Mean difference | 95% interval | Significant? |
|---|---|---|---|---|
| Dense (bge-small) vs BM25 | NDCG@10 | +0.029 | [-0.015, +0.076] | no |
| Dense (bge-small) vs BM25 | MRR@10 | +0.019 | [-0.030, +0.070] | no |
| Hybrid (RRF) vs BM25 | NDCG@10 | +0.051 | [+0.026, +0.078] | yes |
| Hybrid (RRF) vs BM25 | MRR@10 | +0.047 | [+0.020, +0.075] | yes |
| Hybrid (RRF) vs Dense (bge-small) | NDCG@10 | +0.022 | [-0.013, +0.056] | no |
| Hybrid (RRF) vs Dense (bge-small) | MRR@10 | +0.028 | [-0.013, +0.069] | no |
| Hybrid + rerank vs Hybrid (RRF) | NDCG@10 | +0.032 | [+0.003, +0.062] | yes |
| Hybrid + rerank vs Hybrid (RRF) | MRR@10 | +0.032 | [-0.002, +0.068] | no |
| Hybrid + rerank vs BM25 | NDCG@10 | +0.083 | [+0.048, +0.120] | yes |
| Hybrid + rerank vs BM25 | MRR@10 | +0.079 | [+0.042, +0.119] | yes |

## Where do the systems disagree? (correct paper in top 10)

### Dense (bge-small) vs BM25: Dense (bge-small) wins 17 queries, BM25 wins 4

**Only Dense (bge-small) finds it:**

- "What standards should be established for creating effective dialogue systems?" (rank BM25: >100, rank Dense (bge-small): 2)
- "How do adversarial techniques enable the extraction and reuse of sensitive data within deep learning models?" (rank BM25: >100, rank Dense (bge-small): 6)
- "Finding methods to accurately predict detailed characteristics from aerial images without extensive manual labeling" (rank BM25: 31, rank Dense (bge-small): 8)
- "Discovering precise subgraphs within graphs that significantly influence predictions through advanced node-level interventions." (rank BM25: 12, rank Dense (bge-small): 3)
- "How do new optimization techniques ensure accurate causal discovery in diverse data environments?" (rank BM25: 21, rank Dense (bge-small): 2)
- "A survey of contemporary face recognition techniques encompassing both classical and modern deep learning approaches." (rank BM25: 12, rank Dense (bge-small): 1)
- "How does promoting less popular items improve recommendation system performance?" (rank BM25: 36, rank Dense (bge-small): 1)
- "cell image analysis variation reduction" (rank BM25: 16, rank Dense (bge-small): 6)

**Only BM25 finds it:**

- "How do different optimization techniques affect the accuracy and efficiency of physics-informed neural networks in complex system modeling?" (rank BM25: 2, rank Dense (bge-small): 33)
- "A scalable Transformer architecture needed for handling long sequences without assuming sparsity, offering both practical benefits and theoretical guarantees." (rank BM25: 1, rank Dense (bge-small): 15)
- "How do context-sensitive queries enhance a model's understanding of detailed object descriptions?" (rank BM25: 1, rank Dense (bge-small): >100)
- "hybrid lstm resnet dynamics simulation" (rank BM25: 1, rank Dense (bge-small): 28)

### Hybrid (RRF) vs BM25: Hybrid (RRF) wins 14 queries, BM25 wins 1

**Only Hybrid (RRF) finds it:**

- "Finding methods to accurately predict detailed characteristics from aerial images without extensive manual labeling" (rank BM25: 31, rank Hybrid (RRF): 5)
- "Discovering precise subgraphs within graphs that significantly influence predictions through advanced node-level interventions." (rank BM25: 12, rank Hybrid (RRF): 1)
- "How do new optimization techniques ensure accurate causal discovery in diverse data environments?" (rank BM25: 21, rank Hybrid (RRF): 6)
- "A survey of contemporary face recognition techniques encompassing both classical and modern deep learning approaches." (rank BM25: 12, rank Hybrid (RRF): 3)
- "How does promoting less popular items improve recommendation system performance?" (rank BM25: 36, rank Hybrid (RRF): 6)
- "cell image analysis variation reduction" (rank BM25: 16, rank Hybrid (RRF): 4)
- "How does leveraging a multi-domain dataset improve intent recognition across different conversation contexts?" (rank BM25: 12, rank Hybrid (RRF): 2)
- "How do diverse perspectives align with automated data labeling using large language models?" (rank BM25: >100, rank Hybrid (RRF): 8)

**Only BM25 finds it:**

- "How do context-sensitive queries enhance a model's understanding of detailed object descriptions?" (rank BM25: 1, rank Hybrid (RRF): 11)

### Hybrid (RRF) vs Dense (bge-small): Hybrid (RRF) wins 4 queries, Dense (bge-small) wins 4

**Only Hybrid (RRF) finds it:**

- "How do different optimization techniques affect the accuracy and efficiency of physics-informed neural networks in complex system modeling?" (rank Dense (bge-small): 33, rank Hybrid (RRF): 6)
- "A scalable Transformer architecture needed for handling long sequences without assuming sparsity, offering both practical benefits and theoretical guarantees." (rank Dense (bge-small): 15, rank Hybrid (RRF): 1)
- "A framework for creating detailed simulated environments to enhance robotic object detection and tracking performance in dynamic scenarios." (rank Dense (bge-small): 18, rank Hybrid (RRF): 8)
- "hybrid lstm resnet dynamics simulation" (rank Dense (bge-small): 28, rank Hybrid (RRF): 1)

**Only Dense (bge-small) finds it:**

- "What standards should be established for creating effective dialogue systems?" (rank Dense (bge-small): 2, rank Hybrid (RRF): 36)
- "How do adversarial techniques enable the extraction and reuse of sensitive data within deep learning models?" (rank Dense (bge-small): 6, rank Hybrid (RRF): 21)
- "How do enhanced underwater images benefit from using advanced PDE-based techniques?" (rank Dense (bge-small): 1, rank Hybrid (RRF): 33)
- "Developing a novel prompting technique that enhances a language model’s capability to handle mixed textual and tabular data for improved few-shot learning outcomes." (rank Dense (bge-small): 7, rank Hybrid (RRF): 25)

## Queries NO system finds in the top 10: 3

Read these. They are usually vague queries (many papers fit) or label noise, not model failures.

- "What challenges does current research face in improving text summarization quality?"
- "How does a new method improve feature learning for various machine learning tasks?"
- "How can a text-to-image model be adapted to directly manipulate images based on textual prompts?"
