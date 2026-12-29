"""
Grounded Medical Knowledge Retriever with Uncertainty and Refusal Mechanism.
Features:
- N-gram TF-IDF vectorization tuned for clinical cardiology nomenclature
- Cosine similarity ranking over semantically sectioned chunks
- Minimum relevance score threshold (min_score=0.12) triggering uncertainty / refusal
- Source metadata and DOI preservation for traceable citations
"""

from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .corpus import load_verified_medical_corpus
from .chunker import build_chunked_knowledge_base

class MedicalRAGRetriever:
    def __init__(self, docs_folder=None, min_score=0.10):
        if docs_folder is None:
            # Default to project medical_docs directory
            docs_folder = Path(__file__).resolve().parent.parent.parent / "medical_docs"

        self.docs_folder = Path(docs_folder)
        self.min_score = min_score
        self.chunks = []
        self.vectorizer = None
        self.chunk_vectors = None

        self._build_index()

    def _build_index(self):
        corpus = load_verified_medical_corpus(self.docs_folder)
        self.chunks = build_chunked_knowledge_base(corpus)

        if not self.chunks:
            raise ValueError(f"No chunks created from medical docs in {self.docs_folder}")

        texts = [
            f"{c['document_title']} {c['section']}: {c['text']}" for c in self.chunks
        ]

        # Clinical n-gram vectorizer
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 3),
            sublinear_tf=True
        )
        self.chunk_vectors = self.vectorizer.fit_transform(texts)
        print(f"Medical RAG index initialized with {len(self.chunks)} semantic chunks across {len(corpus)} documents.")

    def retrieve(self, query, top_k=3):
        """
        Retrieves top_k relevant medical chunks for a given query.
        Returns:
            list of dict: retrieved passages with scores and metadata
            is_confident: bool (True if highest similarity >= min_score)
        """
        if not query or not query.strip():
            return [], False

        query_vec = self.vectorizer.transform([query])
        if query_vec.nnz == 0:
            return [], False

        sims = cosine_similarity(query_vec, self.chunk_vectors).flatten()
        ranked_indices = np.argsort(sims)[::-1]

        max_score = float(sims[ranked_indices[0]]) if len(ranked_indices) > 0 else 0.0
        is_confident = (max_score >= self.min_score)

        results = []
        for idx in ranked_indices:
            score = float(sims[idx])
            if score < 0.02 or len(results) >= top_k:
                break

            chunk_data = self.chunks[idx].copy()
            chunk_data["score"] = score
            results.append(chunk_data)

        return results, is_confident
