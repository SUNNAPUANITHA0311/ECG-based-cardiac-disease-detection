
from retriever import create_retriever, retrieve_documents
from answer_generator import generate_answer


def main():
    # Step 1: Create the document retriever
    all_chunks, vectorizer, chunk_vectors = create_retriever()

    # Step 2: Ask a question
    question = "What is myocardial infarction?"

    # Step 3: Retrieve relevant information
    results = retrieve_documents(
        question=question,
        all_chunks=all_chunks,
        vectorizer=vectorizer,
        chunk_vectors=chunk_vectors,
        top_k=2
    )

    # Step 4: Display retrieved information
    print("\n========== RETRIEVED INFORMATION ==========")

    for i, result in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Source:", result["source"])
        print("Similarity score:", round(result["score"], 4))
        print("Text:", result["text"])

    # Step 5: Generate a response from the retrieved text
    answer = generate_answer(question, results)

    print("\n========== RAG ANSWER ==========")
    print(answer)


if __name__ == "__main__":
    main()

