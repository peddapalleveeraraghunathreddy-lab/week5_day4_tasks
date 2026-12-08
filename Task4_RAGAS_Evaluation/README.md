# Task 4 – RAGAS Evaluation (Ollama)

This is a standalone RAG + evaluation project. It reads the independent sample source files and `golden_30.jsonl` created in Task 3.

## Models
- Answer generation and RAGAS judge: `llama3.2:latest`
- Embeddings: `nomic-embed-text:latest`
- Ollama endpoint: `http://localhost:11434`

## Folder placement
Keep these two folders as siblings:
```text
Week5_Day4_Tasks/
├── Task3_Golden_Dataset/
└── Task4_RAGAS_Evaluation/
```

## Install dependencies
Activate the parent `.venv`, then from this folder run:
```powershell
pip install -r requirements.txt
```

## Run the pipeline for 5 questions first
```powershell
python run_pipeline.py --limit 5
```

## Evaluate the first 5 questions
```powershell
python evaluate_ragas.py --limit 5
```

## Run all 30 questions
```powershell
python run_pipeline.py
python evaluate_ragas.py
```

Outputs:
- `evaluation_dataset.jsonl`: question, answer, retrieved contexts, ground truth and source metadata
- `ragas_scores.csv`: per-question metric scores

## Four metrics in business language
- **Faithfulness:** Does the answer stick to the information retrieved, without inventing facts?
- **Answer Relevancy:** Does the answer actually address the employee's question?
- **Context Precision:** Are the retrieved passages useful, rather than mostly irrelevant?
- **Context Recall:** Did retrieval find the information needed to support the reference answer?

## Important
The first run may take time because Ollama must create local embeddings and generate answers. Keep Ollama running. If RAGAS or LangChain reports an import/API compatibility error, share the full traceback before changing package versions.
