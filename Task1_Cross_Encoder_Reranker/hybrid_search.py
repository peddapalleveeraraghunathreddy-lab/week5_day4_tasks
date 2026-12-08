
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util

from sample_data import documents


class HybridSearch:

    def __init__(self):

        self.documents = documents

        print("Preparing BM25 index...")

        self.tokenized_docs = [
            doc["text"].lower().split()
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(self.tokenized_docs)

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.doc_embeddings = self.model.encode(
            [doc["text"] for doc in self.documents],
            convert_to_tensor=True,
            show_progress_bar=True
        )

        print("Hybrid search initialized successfully!")

    def search(self, query, top_k=20):

        # BM25 retrieval
        bm25_scores = self.bm25.get_scores(
            query.lower().split()
        )

        bm25_rank = sorted(
            range(len(self.documents)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )

        # Vector retrieval
        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True
        )

        vector_scores = util.cos_sim(
            query_embedding,
            self.doc_embeddings
        )[0].cpu().numpy()

        vector_rank = sorted(
            range(len(self.documents)),
            key=lambda i: vector_scores[i],
            reverse=True
        )

        # Reciprocal Rank Fusion
        combined_scores = {}
        rrf_k = 60

        for rank, index in enumerate(bm25_rank, start=1):

            combined_scores[index] = (
                combined_scores.get(index, 0)
                + 1 / (rrf_k + rank)
            )

        for rank, index in enumerate(vector_rank, start=1):

            combined_scores[index] = (
                combined_scores.get(index, 0)
                + 1 / (rrf_k + rank)
            )

        # Sort by combined score
        ranked_indices = sorted(
            combined_scores,
            key=combined_scores.get,
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:

            doc = self.documents[index].copy()

            doc["hybrid_score"] = float(
                combined_scores[index]
            )

            results.append(doc)

        return results
