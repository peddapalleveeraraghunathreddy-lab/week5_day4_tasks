# Task 1 – Cross-Encoder Reranker

## Project Overview
Implemented a Cross-Encoder reranking system using BM25 and vector-based hybrid search.

## Technologies Used
- Python
- Sentence Transformers
- BM25
- Vector Search
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder

## Implementation
1. Created 50 sample enterprise document chunks.
2. Implemented BM25 and vector retrieval.
3. Combined retrieval results using Reciprocal Rank Fusion.
4. Retrieved the top 20 documents for each question.
5. Applied Cross-Encoder reranking.
6. Retained the top 5 documents.
7. Evaluated ranking performance using 10 questions.

## Evaluation Results

| Metric | Result |
|---|---:|
| Questions evaluated | 10 |
| Average rank before reranking | 3.30 |
| Average rank after reranking | 1.00 |
| Average reranking latency | 157.77 ms |
| Correct documents in top 5 | 10/10 |

## Conclusion
The Cross-Encoder improved the average correct-document ranking from 3.30 to 1.00. All 10 correct documents appeared in the final top 5 results. The average additional reranking latency was 157.77 milliseconds.

## Bi-Encoder vs Cross-Encoder
A Bi-Encoder generates separate embeddings for queries and documents. A Cross-Encoder evaluates query-document pairs together and produces relevance scores. The Cross-Encoder is used to improve the ordering of initially retrieved documents.