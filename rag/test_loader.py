
from document_loader import load_documents
from pathlib import Path

# Get the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Locate the medical documents folder
documents_folder = project_folder / "medical_docs"

# Load the documents
documents = load_documents(documents_folder)

# Display the loaded content
for document in documents:
    print("\nSource:", document["source"])
    print("Content preview:")
    print(document["text"][:300])

