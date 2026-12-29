
from pathlib import Path

from document_loader import load_documents
from text_chunker import split_text


# Find the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Find the medical documents folder
documents_folder = project_folder / "medical_docs"

# Load the medical documents
documents = load_documents(documents_folder)

# Split each document into smaller chunks
all_chunks = []

for document in documents:
    chunks = split_text(
        document["text"],
        chunk_size=500,
        overlap=50
    )

    for chunk in chunks:
        all_chunks.append({
            "text": chunk,
            "source": document["source"]
        })

# Display the results
print("\n========== CHUNKING RESULTS ==========")
print("Total documents:", len(documents))
print("Total text chunks:", len(all_chunks))

for i, chunk in enumerate(all_chunks, start=1):
    print(f"\n--- Chunk {i} ---")
    print("Source:", chunk["source"])
    print("Content:", chunk["text"][:200])

