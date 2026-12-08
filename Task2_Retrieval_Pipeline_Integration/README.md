# Task 2 – Retrieval Pipeline Integration

## Project Overview
Implemented a configurable enterprise retrieval pipeline using BM25, vector search and Cross-Encoder reranking.

## Technologies Used
- Python
- Sentence Transformers
- BM25
- Vector Search
- Reciprocal Rank Fusion
- Cross-Encoder
- YAML

## Features
1. Configurable BM25 retrieval.
2. Configurable vector retrieval.
3. Optional Cross-Encoder reranking.
4. Configurable top-k retrieval.
5. Configurable chunk size.
6. YAML-based configuration.
7. Reranker ON/OFF comparison.

## Evaluation

Five questions were evaluated using two configurations.

| Metric | Reranker OFF | Reranker ON |
|---|---:|---:|
| Questions evaluated | 5 | 5 |
| Expected documents retrieved | 5 | 5 |

## Default Configuration
- BM25: Enabled
- Vector Search: Enabled
- Cross-Encoder: Enabled
- Initial Top K: 20
- Chunk Size: 100
- Final Top K: 5

## Conclusion
The configurable retrieval pipeline successfully executed with both reranker configurations. Both configurations retrieved the expected documents for all five evaluation questions. Cross-Encoder reranking is retained in the default configuration to improve the ordering of retrieved results.