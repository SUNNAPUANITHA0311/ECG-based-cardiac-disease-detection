from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from document_loader import load_documents
from text_chunker import split_text


def create_retriever():
    project_folder = Path(__file__).resolve().parent.parent
    documents_folder = project_folder / "medical_docs"

    documents = load_documents(documents_folder)

    if not documents:
        raise ValueError("No medical documents found.")

    all_chunks = []

    for document in documents:
        chunks = split_text(document["text"])

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": document["source"]
            })

    if not all_chunks:
        raise ValueError("No text chunks were created.")

    texts = [chunk["text"] for chunk in all_chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    chunk_vectors = vectorizer.fit_transform(texts)

    print(f"\nRetriever created with {len(all_chunks)} chunks.")

    return all_chunks, vectorizer, chunk_vectors


def retrieve_documents(
    question,
    all_chunks,
    vectorizer,
    chunk_vectors,
    top_k=3,
    min_score=0.01
):
    if not question or not question.strip():
        return []

    question_vector = vectorizer.transform([question])

    if question_vector.nnz == 0:
        return []

    similarities = cosine_similarity(
        question_vector,
        chunk_vectors
    ).flatten()

    ranked_indices = similarities.argsort()[::-1]

    results = []

    for index in ranked_indices:
        score = float(similarities[index])

        if score < min_score:
            break

        results.append({
            "text": all_chunks[index]["text"],
            "source": all_chunks[index]["source"],
            "score": score
        })

        if len(results) >= top_k:
            break

    return results