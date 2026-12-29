from pathlib import Path


def load_documents(folder_path):
    folder = Path(folder_path)
    documents = []

    if not folder.exists():
        print(f"Folder not found: {folder}")
        return documents

    for file_path in folder.glob("*.txt"):
        try:
            text = file_path.read_text(encoding="utf-8")

            if text.strip():
                documents.append({
                    "text": text,
                    "source": file_path.name
                })
                print(f"Loaded: {file_path.name}")

        except (OSError, UnicodeError) as error:
            print(f"Error reading {file_path.name}: {error}")

    print(f"\nTotal documents loaded: {len(documents)}")

    return documents