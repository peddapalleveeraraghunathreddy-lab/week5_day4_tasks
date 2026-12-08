# Week 5 Day 4 – RAG and Enterprise Data Tasks

## Project Overview

This project contains four tasks focused on improving Retrieval-Augmented Generation (RAG) systems, building configurable retrieval pipelines, creating a Golden Dataset, and evaluating RAG performance using RAGAS.

## Project Structure

```text
Week5_Day4_Tasks/
│
├── Task1_Cross_Encoder_Reranker/
│   ├── sample_data.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── evaluate_reranker.py
│   └── README.md
│
├── Task2_Retrieval_Pipeline_Integration/
│   ├── config.yaml
│   ├── sample_data.py
│   ├── retrieval_pipeline.py
│   ├── evaluate_comparison.py
│   └── README.md
│
├── Task3_Golden_Dataset/
│   ├── golden_30.jsonl
│   ├── Employee_Records.csv
│   ├── company_database.sql
│   ├── validate_dataset.py
│   └── README.md
│
├── Task4_RAGAS_Evaluation/
│   ├── config.py
│   ├── rag_pipeline.py
│   ├── run_pipeline.py
│   ├── evaluate_ragas.py
│   ├── requirements.txt
│   └── README.md
│
└── README.md
```

## Task 1: Cross-Encoder Reranker

- Implemented hybrid search using BM25 and vector search.
- Retrieved the top 20 relevant documents.
- Applied a Cross-Encoder model to rerank retrieved documents.
- Selected the final top 5 documents.
- Compared document rankings before and after reranking.
- Measured additional reranking latency.

## Task 2: Retrieval Pipeline Integration

- Integrated BM25 and vector retrieval.
- Added configurable retrieval settings using YAML.
- Implemented optional reranking.
- Compared retrieval results with reranking enabled and disabled.
- Tested the pipeline using sample questions.

## Task 3: Golden Dataset Creation

- Created a Golden Dataset containing 30 question-and-answer pairs.
- Included questions from PDF, CSV, and SQL sources.
- Added 5 unanswerable questions.
- Stored questions and expected answers in JSONL format.
- Included source and page information for dataset records.

## Task 4: RAGAS Evaluation

- Integrated the RAG pipeline with the Golden Dataset.
- Used Ollama for local LLM and embedding models.
- Generated answers and retrieved contexts for evaluation.
- Evaluated RAG performance using four metrics:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall
- Saved evaluation results in CSV format.

## Technologies Used

- Python
- Retrieval-Augmented Generation (RAG)
- BM25
- Vector Search
- Sentence Transformers
- Cross-Encoder
- YAML
- JSONL
- Ollama
- RAGAS
- Pandas
- Hugging Face

## Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies for the required task using its `requirements.txt` file.

## Running the Tasks

Run commands from the respective task folders.

**Task 1:**

```bash
python evaluate_reranker.py
```

**Task 2:**

```bash
python evaluate_comparison.py
```

**Task 3:**

```bash
python validate_dataset.py
```

**Task 4:**

```bash
python run_pipeline.py --limit 5
python evaluate_ragas.py --limit 5
```

For complete RAGAS evaluation, run:

```bash
python run_pipeline.py
python evaluate_ragas.py
```

## Author

Developed as part of the Week 5 Day 4 training assignments.