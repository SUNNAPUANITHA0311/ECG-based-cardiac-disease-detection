
from text_chunker import split_text

# Sample text for testing
text = """
Conduction Disturbance (CD): These involve abnormalities in the
electrical conduction of the heart.

Hypertrophy (HYP): This refers to an increase in the size or
thickness of heart muscle.

Myocardial Infarction (MI): This occurs when part of the heart
muscle is injured due to inadequate blood supply.
"""

# Split the text into smaller chunks
chunks = split_text(text, chunk_size=150, overlap=20)

# Display the results
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {i} ---")
    print(chunk)

