
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder, util

from sample_data import documents


class RetrievalPipeline:

    def __init__(self, config_path="config.yaml",overrides=None):

        # Load YAML configuration
        with open(config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.settings = self.config["retrieval"]
        if overrides:
            self.settings.update(overrides)
        self.models = self.config["models"]

        self.use_bm25 = self.settings["use_bm25"]
        self.use_vector = self.settings["use_vector"]
        self.use_reranker = self.settings["use_reranker"]

        self.top_k = self.settings["top_k"]
        self.chunk_size = self.settings["chunk_size"]
        self.final_top_k = self.settings["final_top_k"]

        if not self.use_bm25 and not self.use_vector:
            raise ValueError(
                "At least one retrieval method must be enabled."
            )

        # Create document chunks
        self.chunks = self.create_chunks()

        # Initialize BM25
        if self.use_bm25:
            self.tokenized_docs = [
                chunk["text"].lower().split()
                for chunk in self.chunks
            ]

            self.bm25 = BM25Okapi(self.tokenized_docs)

        # Initialize vector model
        if self.use_vector:
            self.embedding_model = SentenceTransformer(
                self.models["embedding_model"]
            )

            self.embeddings = self.embedding_model.encode(
                [chunk["text"] for chunk in self.chunks],
                convert_to_tensor=True
            )

        # Initialize reranker
        if self.use_reranker:
            self.reranker = CrossEncoder(
                self.models["reranker_model"]
            )

        print("Retrieval pipeline initialized successfully!")

    def create_chunks(self):

        chunks = []

        for doc in documents:

            words = doc["text"].split()

            for start in range(0, len(words), self.chunk_size):

                chunk_text = " ".join(
                    words[start:start + self.chunk_size]
                )

                chunks.append({
                    "id": doc["id"],
                    "text": chunk_text
                })

        return chunks

    def search(self, query):

        combined_scores = {}

        # BM25 search
        if self.use_bm25:

            scores = self.bm25.get_scores(
                query.lower().split()
            )

            bm25_rank = sorted(
                range(len(self.chunks)),
                key=lambda i: scores[i],
                reverse=True
            )

            for rank, index in enumerate(bm25_rank, start=1):

                combined_scores[index] = (
                    combined_scores.get(index, 0)
                    + 1 / (60 + rank)
                )

        # Vector search
        if self.use_vector:

            query_embedding = self.embedding_model.encode(
                query,
                convert_to_tensor=True
            )

            scores = util.cos_sim(
                query_embedding,
                self.embeddings
            )[0].cpu().numpy()

            vector_rank = sorted(
                range(len(self.chunks)),
                key=lambda i: scores[i],
                reverse=True
            )

            for rank, index in enumerate(vector_rank, start=1):

                combined_scores[index] = (
                    combined_scores.get(index, 0)
                    + 1 / (60 + rank)
                )

        # Retrieve initial top K
        ranked_indices = sorted(
            combined_scores,
            key=combined_scores.get,
            reverse=True
        )

        retrieved = []

        for index in ranked_indices[:self.top_k]:

            result = self.chunks[index].copy()

            result["retrieval_score"] = float(
                combined_scores[index]
            )

            retrieved.append(result)

        # Apply Cross-Encoder when enabled
        if self.use_reranker and retrieved:

            pairs = [
                (query, doc["text"])
                for doc in retrieved
            ]

            scores = self.reranker.predict(pairs)

            for doc, score in zip(retrieved, scores):

                doc["reranker_score"] = float(score)

            retrieved.sort(
                key=lambda x: x["reranker_score"],
                reverse=True
            )

        # Return final results
        return retrieved[:self.final_top_k]
