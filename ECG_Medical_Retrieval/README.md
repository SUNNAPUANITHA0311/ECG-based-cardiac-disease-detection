# ECG Medical Reference Retrieval Module

A standalone Python module for retrieving short, curated medical reference passages for the five PTB-XL diagnostic superclasses: `CD`, `HYP`, `MI`, `NORM`, and `STTC`.

## What it does

- Filters the knowledge base to the requested ECG class.
- Ranks the class-specific passages with TF-IDF and cosine similarity.
- Returns structured dictionaries containing `id`, `class`, `title`, `organization`, `url`, `passage`, and `relevance_score`.
- Requires no API key, hosted service, database server, or trained CNN.

## Project structure

```text
ECG_Medical_Retrieval/
├── rag/
│   ├── __init__.py
│   ├── retrieve.py
│   └── documents/
│       └── medical_references.json
├── tests/
│   └── test_retrieval.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Run in VS Code (Windows)

Open this folder in VS Code, then use Terminal > New Terminal.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m rag.retrieve
```

When prompted, enter a class such as `MI` and a query such as `heart attack ECG troponin`.

## Run tests

```powershell
python -m pytest -q
```

Tests cover all five classes, metadata fields, result limits, invalid inputs, and class filtering.

## Integration example

From the project root, the main project's code can call:

```python
from rag.retrieve import retrieve_references

references = retrieve_references(
    class_code="MI",
    query="myocardial infarction and ST changes",
    top_k=3,
)

for reference in references:
    print(reference["title"])
    print(reference["passage"])
    print(reference["url"])
```

The caller can pass the predicted class from the ECG model. If the model is multilabel, call the function separately for each predicted class. The return value is a list of dictionaries, suitable for later use in a report or RAG pipeline.

If the main project already has a `rag` package, copy the `retrieve_references` function and its JSON data into that package carefully, or rename the module to avoid filename conflicts. Keep the reference JSON path relative to `retrieve.py`, as implemented here.

## Reference-data notes

The JSON contains concise educational summaries associated with the listed sources. Verify each passage against its linked source and review the text with a qualified medical professional before using it in a formal medical knowledge base. Keep source URLs and titles with retrieved passages. Do not treat retrieved text or a model prediction as a clinical diagnosis.

Key source links:
- PTB-XL on PhysioNet: https://physionet.org/content/ptb-xl/1.0.3/
- PTB-XL paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC7248071/
- NHLBI, Heart Attack: Diagnosis: https://www.nhlbi.nih.gov/health/heart-attack/diagnosis
- Merck Manual Professional, Electrocardiography: https://www.merckmanuals.com/professional/cardiovascular-disorders/cardiovascular-tests-and-procedures/electrocardiography
- MedlinePlus, Electrocardiogram: https://medlineplus.gov/ency/article/003868.htm

## Retrieval limitations

TF-IDF is a lightweight lexical retrieval baseline. Its score is a text-similarity score, not a medical confidence score or proof that a source confirms the prediction. This module retrieves references; it does not diagnose, train the ECG model, calculate SHAP values, or generate medical advice.
