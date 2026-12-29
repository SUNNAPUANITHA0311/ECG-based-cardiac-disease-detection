from retriever import create_retriever, retrieve_documents


all_chunks, vectorizer, chunk_vectors = create_retriever()

questions = [
    "What is myocardial infarction?",
    "What is hypertrophy?",
    "What are the symptoms of a heart attack?",
    "What is arrhythmia?",
    "How can I keep my heart healthy?",
    "What is an ECG?",
    "What is the capital of India?"
]

for question in questions:

    print("\n" + "=" * 50)
    print("Question:", question)

    results = retrieve_documents(
        question,
        all_chunks,
        vectorizer,
        chunk_vectors,
        top_k=3
    )

    if results:
        for result in results:
            print("\nSource:", result["source"])
            print("Score:", round(result["score"], 4))
            print("Text:", result["text"])
    else:
        print("No relevant information found.")