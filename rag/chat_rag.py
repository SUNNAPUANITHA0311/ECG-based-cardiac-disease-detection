from retriever import create_retriever, retrieve_documents
from answer_generator import generate_answer


def main():
    print("=" * 50)
    print(" ECG CARDIAC DISEASE INFORMATION CHATBOT")
    print("=" * 50)

    all_chunks, vectorizer, chunk_vectors = create_retriever()

    print("\nChatbot is ready!")
    print("Ask questions about ECG and heart health.")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("Chatbot: Goodbye!")
            break

        if not question:
            print("Chatbot: Please enter a question.\n")
            continue

        results = retrieve_documents(
            question=question,
            all_chunks=all_chunks,
            vectorizer=vectorizer,
            chunk_vectors=chunk_vectors,
            top_k=3
        )

        answer = generate_answer(question, results)

        print("\nChatbot:", answer)
        print()


if __name__ == "__main__":
    main()