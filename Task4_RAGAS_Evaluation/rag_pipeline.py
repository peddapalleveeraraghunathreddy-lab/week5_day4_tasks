
import csv
import json
import re
from pathlib import Path

import numpy as np
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pypdf import PdfReader

from config import (
    OLLAMA_BASE_URL,
    GENERATION_MODEL,
    EMBEDDING_MODEL,
    TOP_K
)

ROOT = Path(__file__).resolve().parent
TASK3_ROOT = (ROOT / "../Task3_Golden_Dataset").resolve()


def load_source_documents():
    """Load PDF, CSV and SQL source documents."""

    documents = []

    # Load PDF documents
    pdf_folder = TASK3_ROOT / "source_pdfs"

    for pdf_file in pdf_folder.glob("*.pdf"):
        reader = PdfReader(str(pdf_file))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            chunks = re.split(r"\n{2,}", text)

            for chunk in chunks:
                chunk = " ".join(chunk.split())

                if len(chunk) > 30:
                    documents.append({
                        "text": chunk,
                        "source": pdf_file.name,
                        "page": page_number
                    })

    # Load CSV documents
    csv_path = TASK3_ROOT / "source_csv" / "Employee_Records.csv"

    if csv_path.exists():
        with csv_path.open(
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                documents.append({
                    "text": "Employee record: " + ", ".join(
                        f"{key}: {value}"
                        for key, value in row.items()
                    ),
                    "source": csv_path.name,
                    "page": None
                })

    # Load SQL documents
    sql_path = TASK3_ROOT / "source_sql" / "company_database.sql"

    if sql_path.exists():
        sql_text = sql_path.read_text(encoding="utf-8")

        statements = sql_text.split(";")

        for statement in statements:
            statement = " ".join(statement.split())

            if len(statement) > 20:
                documents.append({
                    "text": statement,
                    "source": sql_path.name,
                    "page": None
                })

    if not documents:
        raise FileNotFoundError(
            "No source documents found. Check Task3_Golden_Dataset."
        )

    print(f"Loaded {len(documents)} source chunks.")

    return documents


class LocalRAGPipeline:

    def __init__(self):

        self.llm = ChatOllama(
            model=GENERATION_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0
        )

        self.embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL
        )

        self.documents = load_source_documents()

        texts = [
            document["text"]
            for document in self.documents
        ]

        vectors = self.embeddings.embed_documents(texts)

        self.document_vectors = np.array(
            vectors,
            dtype=np.float32
        )

        norms = np.linalg.norm(
            self.document_vectors,
            axis=1,
            keepdims=True
        )

        self.document_vectors = (
            self.document_vectors /
            np.maximum(norms, 1e-12)
        )

    def retrieve(self, question, top_k=TOP_K):

        query_vector = np.array(
            self.embeddings.embed_query(question),
            dtype=np.float32
        )

        query_vector = (
            query_vector /
            max(np.linalg.norm(query_vector), 1e-12)
        )

        scores = self.document_vectors @ query_vector

        best_indices = np.argsort(scores)[::-1][:top_k]

        return [
            self.documents[index]
            for index in best_indices
        ]

    def answer(self, question, retrieved_documents):

        contexts = [
            document["text"]
            for document in retrieved_documents
        ]

        context_text = "\n\n".join(contexts)

        prompt = f"""
You are an enterprise policy and data assistant.

Answer the question using ONLY the supplied context.

If the answer is not available in the context,
reply exactly: I don't know

Do not invent information.

Context:
{context_text}

Question:
{question}

Answer:
"""

        response = self.llm.invoke(prompt)

        return response.content.strip(), contexts


def run_pipeline_for_dataset(
    dataset_path,
    output_path,
    limit=None
):
    """
    Run the RAG pipeline for golden dataset questions.

    Save question, answer, contexts and ground truth
    as JSON Lines.
    """

    pipeline = LocalRAGPipeline()

    dataset_path = Path(dataset_path)
    output_path = Path(output_path)

    records = []

    with dataset_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in golden dataset "
                    f"at line {line_number}: {error}"
                )

    if limit is not None:
        records = records[:limit]

    results = []

    for index, item in enumerate(records, start=1):

        question = item["question"]

        retrieved_documents = pipeline.retrieve(question)

        answer, contexts = pipeline.answer(
            question,
            retrieved_documents
        )

        result = {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": item["ground_truth"],
            "source": item["source"],
            "page": item.get("page")
        }

        results.append(result)

        print(f"\n[{index}/{len(records)}] {question}")
        print(f"Answer: {answer}")

    # Save one JSON object per physical line
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n"
    ) as file:

        for result in results:

            json_line = json.dumps(
                result,
                ensure_ascii=False
            )

            file.write(json_line + "\n")

    print(
        f"\nSaved {len(results)} records to: "
        f"{output_path}"
    )

    return results
