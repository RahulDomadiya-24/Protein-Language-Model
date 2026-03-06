import faiss
import numpy as np


class SimilarityEngine:

    def __init__(self, embedding_dim):

        self.embedding_dim = embedding_dim

        # Use Inner Product for cosine similarity
        self.index = faiss.IndexFlatIP(embedding_dim)

        self.protein_ids = []

    # =========================================================
    # Add embeddings to FAISS index
    # =========================================================
    def add_embeddings(self, embeddings, ids):

        embeddings = embeddings.detach().cpu().numpy().astype("float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)

        self.protein_ids.extend(ids)

    # =========================================================
    # Search similar embeddings
    # =========================================================
    def search(self, query_embedding, top_k=5):

        # Prevent search on empty index
        if self.index.ntotal == 0:
            return []

        query = query_embedding.detach().cpu().numpy().astype("float32")

        # Normalize query vector
        faiss.normalize_L2(query)

        distances, indices = self.index.search(query, top_k)

        results = []

        for idx, dist in zip(indices[0], distances[0]):

            # Skip invalid FAISS filler values
            if idx == -1:
                continue

            if idx >= len(self.protein_ids):
                continue

            if dist < -1 or dist > 1e5:
                continue

            results.append({
                "protein_id": self.protein_ids[idx],
                "score": float(dist)
            })

        return results