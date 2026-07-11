"""
vectorstore.py
Wraps sentence-transformers (for embeddings) and FAISS (for similarity search)
into a simple in-memory vector store. No external DB or paid API needed
for the embedding step -- everything here runs locally.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Small, fast, free local embedding model (~80MB download on first run)
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []  # parallel list: chunks[i] corresponds to vector i

    def build(self, chunks: list[dict]):
        """Embed all chunks and build a FAISS index over them."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        embeddings = self.model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True
        )
        embeddings = embeddings.astype("float32")

        # Normalize so inner product == cosine similarity
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        """Return the top_k most relevant chunks for a query."""
        if self.index is None:
            return []

        query_vec = self.model.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            result = dict(self.chunks[idx])
            result["score"] = float(score)
            results.append(result)
        return results
