import re


def split_text(text, chunk_size=500, overlap=50):
    sections = re.split(r"\n(?=## )|\n\s*\n", text)

    chunks = []

    for section in sections:
        section = section.strip()

        if not section:
            continue

        sentences = re.split(r"(?<=[.!?])\s+", section)

        current_chunk = ""

        for sentence in sentences:
            if not sentence:
                continue

            if len(current_chunk) + len(sentence) + 1 > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                current_chunk = sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

    return chunks