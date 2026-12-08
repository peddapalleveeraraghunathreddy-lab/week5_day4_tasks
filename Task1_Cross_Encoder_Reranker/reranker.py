
from sentence_transformers import CrossEncoder
import time


class CrossEncoderReranker:

    def __init__(self):

        print("Loading Cross-Encoder model...")

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print("Cross-Encoder loaded successfully!")

    def rerank(self, query, documents, top_k=5):

        if not documents:
            return [], 0.0

        start_time = time.perf_counter()

        pairs = [
            (query, doc["text"])
            for doc in documents
        ]

        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        ranked_documents = []

        for doc, score in zip(documents, scores):

            result = doc.copy()

            result["reranker_score"] = float(score)

            ranked_documents.append(result)

        ranked_documents.sort(
            key=lambda item: item["reranker_score"],
            reverse=True
        )

        end_time = time.perf_counter()

        latency = (
            end_time - start_time
        ) * 1000

        return ranked_documents[:top_k], latency
