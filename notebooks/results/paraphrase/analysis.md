# Analysis (600 queries)

## Is the difference real? (paired bootstrap, 95% interval)

| Comparison | Metric | Mean difference | 95% interval | Significant? |
|---|---|---|---|---|
| Dense (bge-small) vs BM25 | NDCG@10 | +0.021 | [-0.004, +0.046] | no |
| Dense (bge-small) vs BM25 | MRR@10 | +0.014 | [-0.014, +0.042] | no |
| Hybrid (RRF) vs BM25 | NDCG@10 | +0.044 | [+0.029, +0.058] | yes |
| Hybrid (RRF) vs BM25 | MRR@10 | +0.045 | [+0.028, +0.062] | yes |
| Hybrid (RRF) vs Dense (bge-small) | NDCG@10 | +0.023 | [+0.004, +0.041] | yes |
| Hybrid (RRF) vs Dense (bge-small) | MRR@10 | +0.031 | [+0.009, +0.052] | yes |
| Hybrid + rerank vs Hybrid (RRF) | NDCG@10 | +0.036 | [+0.019, +0.053] | yes |
| Hybrid + rerank vs Hybrid (RRF) | MRR@10 | +0.037 | [+0.018, +0.057] | yes |
| Hybrid + rerank vs BM25 | NDCG@10 | +0.079 | [+0.058, +0.101] | yes |
| Hybrid + rerank vs BM25 | MRR@10 | +0.082 | [+0.059, +0.107] | yes |
| Dense (fine-tuned) vs Dense (bge-small) | NDCG@10 | +0.017 | [+0.004, +0.031] | yes |
| Dense (fine-tuned) vs Dense (bge-small) | MRR@10 | +0.021 | [+0.005, +0.037] | yes |
| Hybrid (RRF, fine-tuned) vs Hybrid (RRF) | NDCG@10 | -0.001 | [-0.009, +0.008] | no |
| Hybrid (RRF, fine-tuned) vs Hybrid (RRF) | MRR@10 | +0.000 | [-0.010, +0.011] | no |
| Hybrid (fine-tuned) + rerank vs Hybrid + rerank | NDCG@10 | -0.003 | [-0.007, +0.001] | no |
| Hybrid (fine-tuned) + rerank vs Hybrid + rerank | MRR@10 | -0.002 | [-0.007, +0.001] | no |

## Where do the systems disagree? (correct paper in top 10)

### Dense (bge-small) vs BM25: Dense (bge-small) wins 38 queries, BM25 wins 12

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
- "How does adjusting the learning rate schedule impact model performance and training efficiency?" (rank BM25: 1, rank Dense (bge-small): >100)
- "How does pretraining on natural language enhance performance on diverse non-textual tasks?" (rank BM25: 1, rank Dense (bge-small): 21)
- "How do simple auto-regressive models trained on thought processes approximate complex functions and tasks?" (rank BM25: 1, rank Dense (bge-small): 14)
- "deep neural network defense methods effectiveness" (rank BM25: 8, rank Dense (bge-small): 66)

### Hybrid (RRF) vs BM25: Hybrid (RRF) wins 26 queries, BM25 wins 2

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
- "deep neural network defense methods effectiveness" (rank BM25: 8, rank Hybrid (RRF): 19)

### Hybrid (RRF) vs Dense (bge-small): Hybrid (RRF) wins 11 queries, Dense (bge-small) wins 13

**Only Hybrid (RRF) finds it:**

- "How do different optimization techniques affect the accuracy and efficiency of physics-informed neural networks in complex system modeling?" (rank Dense (bge-small): 33, rank Hybrid (RRF): 6)
- "A scalable Transformer architecture needed for handling long sequences without assuming sparsity, offering both practical benefits and theoretical guarantees." (rank Dense (bge-small): 15, rank Hybrid (RRF): 1)
- "A framework for creating detailed simulated environments to enhance robotic object detection and tracking performance in dynamic scenarios." (rank Dense (bge-small): 18, rank Hybrid (RRF): 8)
- "hybrid lstm resnet dynamics simulation" (rank Dense (bge-small): 28, rank Hybrid (RRF): 1)
- "How does adjusting the learning rate schedule impact model performance and training efficiency?" (rank Dense (bge-small): >100, rank Hybrid (RRF): 9)
- "How does pretraining on natural language enhance performance on diverse non-textual tasks?" (rank Dense (bge-small): 21, rank Hybrid (RRF): 3)
- "How do simple auto-regressive models trained on thought processes approximate complex functions and tasks?" (rank Dense (bge-small): 14, rank Hybrid (RRF): 1)
- "large-scale CD dataset synthesis multi-teacher distillation" (rank Dense (bge-small): 11, rank Hybrid (RRF): 2)

**Only Dense (bge-small) finds it:**

- "What standards should be established for creating effective dialogue systems?" (rank Dense (bge-small): 2, rank Hybrid (RRF): 36)
- "How do adversarial techniques enable the extraction and reuse of sensitive data within deep learning models?" (rank Dense (bge-small): 6, rank Hybrid (RRF): 21)
- "How do enhanced underwater images benefit from using advanced PDE-based techniques?" (rank Dense (bge-small): 1, rank Hybrid (RRF): 33)
- "Developing a novel prompting technique that enhances a language model’s capability to handle mixed textual and tabular data for improved few-shot learning outcomes." (rank Dense (bge-small): 7, rank Hybrid (RRF): 25)
- "image clarity enhancement large skies" (rank Dense (bge-small): 2, rank Hybrid (RRF): 21)
- "3D object detection point clouds real-time benchmarks" (rank Dense (bge-small): 1, rank Hybrid (RRF): 11)
- "Does providing visual explanations improve users' ability to identify incorrect predictions from image classifiers?" (rank Dense (bge-small): 1, rank Hybrid (RRF): 11)
- "llm popularity clusters hierarchy" (rank Dense (bge-small): 1, rank Hybrid (RRF): 19)

### Dense (fine-tuned) vs Dense (bge-small): Dense (fine-tuned) wins 10 queries, Dense (bge-small) wins 8

**Only Dense (fine-tuned) finds it:**

- "How does feature selection improve the performance of machine learning models on large datasets?" (rank Dense (bge-small): 19, rank Dense (fine-tuned): 6)
- "A framework for creating detailed simulated environments to enhance robotic object detection and tracking performance in dynamic scenarios." (rank Dense (bge-small): 18, rank Dense (fine-tuned): 5)
- "hybrid lstm resnet dynamics simulation" (rank Dense (bge-small): 28, rank Dense (fine-tuned): 1)
- "How does pretraining on natural language enhance performance on diverse non-textual tasks?" (rank Dense (bge-small): 21, rank Dense (fine-tuned): 1)
- "How does increasing transformer depth affect performance across different benchmarks?" (rank Dense (bge-small): 12, rank Dense (fine-tuned): 4)
- "How do simple auto-regressive models trained on thought processes approximate complex functions and tasks?" (rank Dense (bge-small): 14, rank Dense (fine-tuned): 1)
- "Seeking studies that tackle the challenge of classifying real versus fake news across multiple languages and domains using diverse datasets and methodologies." (rank Dense (bge-small): 14, rank Dense (fine-tuned): 6)
- "How can computational models better capture and analyze temporal structures in language to improve natural language processing?" (rank Dense (bge-small): >100, rank Dense (fine-tuned): 8)

**Only Dense (bge-small) finds it:**

- "Discovering precise subgraphs within graphs that significantly influence predictions through advanced node-level interventions." (rank Dense (bge-small): 3, rank Dense (fine-tuned): 14)
- "cell image analysis variation reduction" (rank Dense (bge-small): 6, rank Dense (fine-tuned): 22)
- "Developing a novel prompting technique that enhances a language model’s capability to handle mixed textual and tabular data for improved few-shot learning outcomes." (rank Dense (bge-small): 7, rank Dense (fine-tuned): 29)
- "interactive example selection machine teaching" (rank Dense (bge-small): 2, rank Dense (fine-tuned): 14)
- "How does the SSAE method improve the generation of adversarial examples compared to traditional approaches?" (rank Dense (bge-small): 3, rank Dense (fine-tuned): 14)
- "rl exploration strategies llm integration gym environments" (rank Dense (bge-small): 6, rank Dense (fine-tuned): 23)
- "3D medical image segmentation techniques" (rank Dense (bge-small): 8, rank Dense (fine-tuned): 23)
- "Identifying and mitigating biases in recommendation systems through consideration of exposure patterns and their impact on user preference estimation." (rank Dense (bge-small): 10, rank Dense (fine-tuned): 11)

## Queries NO system finds in the top 10: 6

Read these. They are usually vague queries (many papers fit) or label noise, not model failures.

- "What challenges does current research face in improving text summarization quality?"
- "How does a new method improve feature learning for various machine learning tasks?"
- "How can a text-to-image model be adapted to directly manipulate images based on textual prompts?"
- "Seeking studies offering innovative methods for enhancing model performance across diverse data sources with rigorous theoretical foundations and practical validation."
- "How can we leverage large-scale Web data to improve the completeness of event and movie descriptions?"
- "How does the framework improve convergence for non-smooth optimization problems?"
