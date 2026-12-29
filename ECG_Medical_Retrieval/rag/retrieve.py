"""Class-filtered retrieval of curated ECG medical reference passages.

This module returns passages and source metadata. It does not diagnose disease,
validate a model prediction, or generate medical advice.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

VALID_CLASSES = {"CD", "HYP", "MI", "NORM", "STTC"}
DEFAULT_DATA_FILE = Path(__file__).parent / "documents" / "medical_references.json"

CLASS_DESCRIPTIONS = {
    "CD": "conduction disturbance electrical conduction bundle branch block QRS intervals rhythm",
    "HYP": "hypertrophy ventricular hypertrophy chamber enlargement ECG voltage amplitude",
    "MI": "myocardial infarction heart attack ischemia ECG troponin",
    "NORM": "normal ECG electrocardiogram heart rate rhythm intervals",
    "STTC": "ST segment T wave ST-T changes ischemia ECG",
}


def load_references(data_file: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and minimally validate the JSON reference collection."""
    path = Path(data_file) if data_file is not None else DEFAULT_DATA_FILE
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Reference database must be a JSON list.")

    required = {"id", "class", "title", "organization", "url", "passage", "topics"}
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"Reference entry {index} is missing required fields.")
        if item["class"] not in VALID_CLASSES:
            raise ValueError(f"Reference entry {index} has an unsupported class.")
        if not all(isinstance(item[field], str) and item[field].strip()
                   for field in ("id", "title", "organization", "url", "passage")):
            raise ValueError(f"Reference entry {index} has an empty required text field.")
        if not isinstance(item["topics"], list):
            raise ValueError(f"Reference entry {index} topics must be a list.")
    return data


def retrieve_references(
    class_code: str,
    query: str = "",
    top_k: int = 3,
    data_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return the top matching passages for one ECG superclass.

    Args:
        class_code: One of CD, HYP, MI, NORM, STTC.
        query: Optional user-provided search terms.
        top_k: Maximum number of results to return.
        data_file: Optional alternate JSON file path, useful for tests.

    Returns:
        A list of dictionaries containing source metadata, passage, and
        a TF-IDF cosine similarity score in [0, 1].
    """
    if not isinstance(class_code, str) or class_code.strip().upper() not in VALID_CLASSES:
        raise ValueError("class_code must be one of: CD, HYP, MI, NORM, STTC.")
    if not isinstance(query, str):
        raise ValueError("query must be a string.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    selected_class = class_code.strip().upper()
    entries = [
        entry for entry in load_references(data_file)
        if entry["class"] == selected_class
    ]
    if not entries:
        return []

    query_text = f"{CLASS_DESCRIPTIONS[selected_class]} {query}".strip()
    corpus = [
        f'{entry["title"]} {entry["organization"]} {entry["passage"]} '
        f'{" ".join(entry["topics"])}'
        for entry in entries
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
    )
    document_matrix = vectorizer.fit_transform(corpus)
    query_vector = vectorizer.transform([query_text])
    scores = cosine_similarity(query_vector, document_matrix).ravel()

    ranked_indices = sorted(
        range(len(entries)),
        key=lambda index: (-float(scores[index]), entries[index]["id"]),
    )

    results = []
    for index in ranked_indices[:top_k]:
        entry = entries[index]
        results.append({
            "id": entry["id"],
            "class": entry["class"],
            "title": entry["title"],
            "organization": entry["organization"],
            "url": entry["url"],
            "passage": entry["passage"],
            "relevance_score": round(float(scores[index]), 4),
        })
    return results


if __name__ == "__main__":
    print("ECG Medical Reference Retrieval")
    print("Available classes: CD, HYP, MI, NORM, STTC")
    selected = input("Enter class: ").strip()
    search_text = input("Enter optional search terms: ").strip()
    try:
        found = retrieve_references(selected, search_text, top_k=3)
        if not found:
            print("No references available for this class.")
        for item in found:
            print("\n" + "-" * 72)
            print(f'ID: {item["id"]} | Class: {item["class"]}')
            print(f'Title: {item["title"]}')
            print(f'Organization: {item["organization"]}')
            print(f'Relevance score: {item["relevance_score"]}')
            print(f'Passage: {item["passage"]}')
            print(f'Source: {item["url"]}')
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}")
