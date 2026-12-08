
import argparse
import json
from pathlib import Path

import pandas as pd
from datasets import Dataset

from langchain_ollama import ChatOllama, OllamaEmbeddings

from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.run_config import RunConfig


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path("evaluation_dataset.jsonl")
OUTPUT_FILE = Path("ragas_scores.csv")

OLLAMA_URL = "http://localhost:11434"

JUDGE_MODEL = "llama3.2:1b"
EMBEDDING_MODEL = "nomic-embed-text:latest"


# --------------------------------------------------
# LOAD EVALUATION DATA
# --------------------------------------------------

def load_dataset(limit=None):
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE} not found. Run run_pipeline.py first."
        )

    records = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if limit:
        records = records[:limit]

    if not records:
        raise ValueError("No evaluation records found.")

    formatted_records = []

    for index, record in enumerate(records, start=1):
        question = record.get("question") or record.get("user_input")
        answer = record.get("answer") or record.get("response")
        contexts = (
            record.get("contexts")
            or record.get("retrieved_contexts")
            or []
        )
        ground_truth = (
            record.get("ground_truth")
            or record.get("reference")
            or record.get("expected_answer")
        )

        if isinstance(contexts, str):
            contexts = [contexts]

        if not question or not answer or not ground_truth:
            raise ValueError(
                f"Record {index} is missing question, answer, or ground_truth."
            )

        if not contexts:
            raise ValueError(
                f"Record {index} has no retrieved contexts."
            )

        formatted_records.append({
            "question": str(question),
            "answer": str(answer),
            "contexts": [str(context) for context in contexts],
            "ground_truth": str(ground_truth),
        })

    return formatted_records


# --------------------------------------------------
# SET UP OLLAMA MODELS
# --------------------------------------------------

def create_models():
    judge = ChatOllama(
        model=JUDGE_MODEL,
        base_url=OLLAMA_URL,
        temperature=0,
        num_predict=128,
        client_kwargs={"timeout": 600},
    )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL,
        client_kwargs={"timeout": 600},
    )

    judge_wrapper = LangchainLLMWrapper(judge)
    embedding_wrapper = LangchainEmbeddingsWrapper(embeddings)

    return judge_wrapper, embedding_wrapper


# --------------------------------------------------
# RUN RAGAS EVALUATION
# --------------------------------------------------

def run_evaluation(records):
    evaluation_data = Dataset.from_list(records)

    judge, embeddings = create_models()

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    run_config = RunConfig(
        timeout=600,
        max_retries=1,
        max_wait=10,
        max_workers=1,
        log_tenacity=True,
        seed=42,
    )

    print("\nStarting RAGAS evaluation...")
    print(f"Questions: {len(records)}")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("Workers: 1")
    print("Timeout: 600 seconds per operation\n")

    results = evaluate(
        dataset=evaluation_data,
        metrics=metrics,
        llm=judge,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )

    return results


# --------------------------------------------------
# DISPLAY AND SAVE RESULTS
# --------------------------------------------------

def save_results(results):
    dataframe = results.to_pandas()

    print("\nPER-QUESTION METRICS")
    print(dataframe.to_string(index=False))

    metric_columns = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    available_metrics = [
        column for column in metric_columns
        if column in dataframe.columns
    ]

    print("\nAVERAGE METRICS")

    for metric in available_metrics:
        average = pd.to_numeric(
            dataframe[metric], errors="coerce"
        ).mean()

        if pd.isna(average):
            print(f"{metric}: No valid score")
        else:
            print(f"{metric}: {average:.4f}")

    dataframe.to_csv(OUTPUT_FILE, index=False)

    print(f"\nDetailed scores saved to: {OUTPUT_FILE.resolve()}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of questions to evaluate",
    )

    args = parser.parse_args()

    records = load_dataset(args.limit)

    print(f"Loaded {len(records)} evaluation questions.")

    results = run_evaluation(records)

    save_results(results)


if __name__ == "__main__":
    main()
