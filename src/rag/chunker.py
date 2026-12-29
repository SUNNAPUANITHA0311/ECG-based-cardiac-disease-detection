"""
Section-Aware Semantic Chunker for Medical Text.
Preserves header context, section boundaries, and document citation metadata.
"""

import re

def split_document_semantically(doc_item, max_chunk_chars=600, overlap_chars=50):
    """
    Splits document by sections (## Section) or double newlines, preserving section titles.
    Args:
        doc_item: dict with 'text', 'filename', and 'metadata'
    Returns:
        list of chunk dicts with 'text', 'source', 'section', 'citation'
    """
    text = doc_item["text"]
    meta = doc_item["metadata"]
    filename = doc_item["filename"]

    # Split by markdown headers '## '
    section_pattern = re.compile(r"(^##\s+.*?$)", re.MULTILINE)
    parts = section_pattern.split(text)

    chunks = []
    current_section = "General Introduction"

    for part in parts:
        part_clean = part.strip()
        if not part_clean:
            continue

        if part_clean.startswith("##"):
            current_section = part_clean.lstrip("#").strip()
            continue

        # Split larger sections into paragraphs or sub-chunks
        paragraphs = part_clean.split("\n\n")
        buffer = ""

        for p in paragraphs:
            p = p.strip()
            if not p:
                continue

            if len(buffer) + len(p) + 2 <= max_chunk_chars:
                buffer = f"{buffer}\n\n{p}" if buffer else p
            else:
                if buffer:
                    citation_tag = f"[{meta['issuing_body']}, {meta['year']} | DOI: {meta['doi']}]"
                    chunks.append({
                        "text": buffer,
                        "source": filename,
                        "document_title": meta["title"],
                        "section": current_section,
                        "citation": citation_tag
                    })
                buffer = p

        if buffer:
            citation_tag = f"[{meta['issuing_body']}, {meta['year']} | DOI: {meta['doi']}]"
            chunks.append({
                "text": buffer,
                "source": filename,
                "document_title": meta["title"],
                "section": current_section,
                "citation": citation_tag
            })

    return chunks

def build_chunked_knowledge_base(corpus):
    """
    Processes all documents in corpus into a flat list of semantic chunks with metadata.
    """
    all_chunks = []
    for doc in corpus:
        doc_chunks = split_document_semantically(doc)
        all_chunks.extend(doc_chunks)
    return all_chunks
