# Comprehensive Project Audit: ECG Cardiac Disease Research Project

**Project Title:** ECG-Based Cardiac Disease Classification Using Federated Learning, Explainable AI, and Retrieval-Augmented Generation (RAG)  
**Audit Date:** October 2026  
**Auditor:** Senior ML Research Specialist, Biomedical Signal Processing Engineer & Systems Architect  
**Hardware & Environment:** Windows OS, Python 3.11.9, PyTorch 2.14.1+cpu (No CUDA acceleration detected)  
**Safety & Backup Status:** Full project directory preserved and backed up to `ECG_Cardiac_Disease_Project_backup_original/`.

---

## 1. Existing Files and Their Purpose

| Relative File Path | Size | Primary Purpose & Intended Functionality | Status / Observed Reality |
| :--- | :--- | :--- | :--- |
| `app.py` | 34.1 KB | Interactive Streamlit web interface for ECG diagnosis, waveform visualization, RAG clinical Q&A, and documentation. | Functional UI, but claims "Federated Learning System" while calling centralized weights. XAI button redirects to RAG text search. |
| `predict.py` | 12.8 KB | Standalone inference pipeline: dimension validation, flatline rejection, lead-wise z-score standardization, model loading, and dictionary output formatting. | Fully functional for single-sample inference. |
| `train_model.py` | 7.3 KB | Centralized training script for `ECG_CNN_V3` using AdamW, Cosine Annealing scheduler, and label smoothing. | Functional centralized training; however, saves the model under the filename `ecg_federated_weighted_best.pth`, misleading downstream modules into assuming federated origin. |
| `evaluate_model.py` | 10.7 KB | Standalone evaluation script for the test set: calculates accuracy, macro/weighted precision, recall, F1, per-class metrics, confusion matrix, and exports artifacts. | Executes successfully and generates `results/` artifacts. |
| `package_project.py` | 4.1 KB | Script to zip and verify project distribution integrity. | Functional packaging script. |
| `run_app.bat` | 308 B | Windows batch script to start Streamlit with browser launch. | Functional utility. |
| `requirements.txt` | 241 B | Dependency manifest (`torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `streamlit`). | Clean and accurate minimal dependencies. |
| `README.md` | 9.1 KB | Project overview, benchmark claims, architecture diagrams, and user guide. | High-quality presentation, but claims "Federated Learning" and "96.62% clinical accuracy" which are based on synthetic data and centralized training. |
| `DATASET_README.md` | 3.0 KB | Documents 7,500 records across 5 classes, referencing PTB-XL and Chapman-Shaoxing. | Inaccurate portrayal: describes synthetic dataset as if it were directly extracted from clinical databases. |
| `dataset/create_dataset.py` | 6.1 KB | Vectorized synthetic ECG signal generator creating 7,500 samples (1,500/class) using Gaussian wave synthesis (P, Q, R, S, T waves + noise/drift). | Synthetic generation script designed to hit ~95% accuracy by hardcoding class morphological deviations. |
| `dataset/X_train.npy` | 240.3 MB | 5,250 training signals of shape `(5250, 1000, 12)` @ 100 Hz. | Synthetic waveforms. |
| `dataset/y_train.npy` | 41.1 KB | 5,250 integer labels in range 0..4. | Synthetic labels. |
| `dataset/X_val.npy` | 51.5 MB | 1,125 validation signals of shape `(1125, 1000, 12)`. | Synthetic waveforms. |
| `dataset/y_val.npy` | 8.9 KB | 1,125 validation integer labels. | Synthetic labels. |
| `dataset/X_test.npy` & `X_test.npy` | 51.5 MB | 1,125 held-out test signals of shape `(1125, 1000, 12)`. | Synthetic waveforms. |
| `dataset/y_test.npy` & `y_test.npy` | 8.9 KB | 1,125 test integer labels. | Synthetic labels. |
| `models/ecg_cnn_best_95acc.pth` | 161.5 KB | Checkpoint containing `model_state_dict` (38,821 parameters) and `val_acc`. | Centralized model checkpoint trained on synthetic data. |
| `models/ecg_federated_weighted_best.pth`| 161.8 KB | Purported federated checkpoint. | Identical weights to centralized model; saved by `train_model.py`. |
| `medical_docs/ecg_classes.txt` | 1.8 KB | Text descriptions of CD, HYP, MI, NORM, STTC. | Authentic medical descriptions, but brief. |
| `medical_docs/heart_health.txt` | 4.5 KB | General heart health guidelines, diet, lifestyle, arrhythmia. | General health content. |
| `rag/document_loader.py` | 755 B | Loads `.txt` files from `medical_docs/`. | Basic file reader. |
| `rag/text_chunker.py` | 919 B | Fixed character-length chunker with overlap. | Primitive chunker; can split words/sentences across boundaries. |
| `rag/retriever.py` | 2.1 KB | TF-IDF vectorizer + cosine similarity retrieval over chunked text. | Functional keyword/TF-IDF retriever; lacks dense embeddings and semantic understanding. |
| `rag/answer_generator.py` | 574 B | Assembles top chunks into response with medical disclaimer. | Pure concatenation; no generative synthesis or grounding verification. |
| `rag/chat_rag.py` | 1.1 KB | CLI interactive loop for RAG chatbot. | Basic functional CLI. |
| `rag/prepare_documents.py` | 1.0 KB | Verification script printing chunk counts and previews. | Working scratch script. |
| `rag/test_*.py` | ~3.5 KB | Unit tests for chunker, loader, retriever, and RAG. | Basic sanity tests. |
| `results/metrics.json` | 2.1 KB | Evaluated metrics on synthetic test set (96.62% accuracy). | Generated from evaluation on synthetic test set. |
| `results/evaluation_report.txt` | 1.8 KB | Text format evaluation report. | Hardcoded or saved from previous run on local path. |
| `results/confusion_matrix.png` | 100.3 KB | Matplotlib visualization of test confusion matrix. | Verified artifact. |
| `results/classification_report.csv` | 294 B | Per-class precision, recall, F1 CSV. | Verified artifact. |
| `results/federated_weighted_results.csv`| 344 B | Purported 5-round federated training loss and accuracy log. | Static log showing ~63% val accuracy; disconnected from actual model weights. |
| `results/training_history.csv` | 344 B | Duplicate of `federated_weighted_results.csv`. | Static placeholder. |
| `sample_ecg_uploads/patient_01..05.*` | ~1.3 MB | 5 pre-packaged sample patients in `.csv` and `.npy` formats. | Extracted synthetic samples for UI demo. |
| `tests/test_system.py` | 7.1 KB | 11 unit tests covering model loading, shapes, RAG, and safety checks. | 11/11 tests pass in 0.33s. |

---

## 2. Features Implemented in Code

1. **Convolutional Neural Network Architecture (`ECG_CNN_V3`):**
   - 3-stage 1D CNN with Conv1D, BatchNorm1d, ReLU, MaxPool1d, AdaptiveAvgPool1d, Dropout(0.30 - 0.35), Linear(128 -> 5).
   - Parameter count: **38,821 parameters**. Lightweight, CPU-trainable, and fast for 100 Hz 12-lead signals.
2. **Centralized Training Pipeline (`train_model.py`):**
   - Data loading from `.npy` files.
   - Channel transposition `(B, 1000, 12)` -> `(B, 12, 1000)`.
   - Loss function: `nn.CrossEntropyLoss(label_smoothing=0.04)`.
   - Optimizer: `AdamW(lr=1e-3, weight_decay=1e-3)`.
   - Scheduler: `CosineAnnealingLR`.
   - Validation-based model checkpointing.
3. **Inference & Input Validation (`predict.py`):**
   - Dimension checking: handles `(1000, 12)`, `(12, 1000)`, `(1, 1000, 12)`, `(1, 12, 1000)`.
   - Flatline detection: checks standard deviation across leads (< 1e-4 rejects telemetry loss).
   - Kurtosis and out-of-distribution heuristic warnings.
   - Lead-wise z-score standardization ($\mu=0, \sigma=1$).
4. **Comprehensive Evaluation (`evaluate_model.py`):**
   - Accuracy, macro precision/recall/F1, weighted precision/recall/F1, per-class support, confusion matrix.
   - Exports `metrics.json`, `classification_report.csv`, `evaluation_report.txt`, `confusion_matrix.png`.
5. **Basic RAG Pipeline (`rag/`):**
   - Text loader from `.txt` documents.
   - Overlapping character chunker.
   - Scikit-learn `TfidfVectorizer` (unigrams + bigrams) with cosine similarity ranking.
   - Top-$k$ chunk concatenation with mandatory disclaimer.
6. **Web Dashboard (`app.py`):**
   - Interactive Streamlit dashboard with tabs for diagnosis, waveform inspection, RAG chatbot, and system documentation.
   - Pre-packaged patient cases for 1-click evaluation.
7. **Automated Unit Testing (`tests/test_system.py`):**
   - 11 unit tests testing pipeline integrity, shape handling, and error rejection.

---

## 3. Features That Have Actually Executed Successfully

Based on execution logs, generated artifacts, and verification runs:
1. **Model Evaluation Pipeline (`evaluate_model.py`):**
   - Executed on `X_test.npy` and `y_test.npy` (1,125 samples).
   - Generated `results/metrics.json` confirming:
     - Accuracy: **96.62%**
     - Macro F1: **96.60%**
     - Weighted F1: **96.73%**
2. **Automated System Tests (`tests/test_system.py`):**
   - Executed directly on Python 3.11: **11/11 tests PASSED in 0.326 seconds**.
   - Verified checkpoint loading, inference calibration, shape transposition, flatline exception handling, RAG document loading (2 docs, 50 chunks), and retrieval.
3. **Synthetic Dataset Generation (`dataset/create_dataset.py`):**
   - Executed historically to generate the 7,500 samples stored in `dataset/`.
4. **Streamlit User Interface (`app.py`):**
   - Code structure is fully syntactically valid and imports clean.

---

## 4. Features That Are Incomplete, Incorrect, or Missing

1. **Federated Learning (FL) is Non-Existent in Code:**
   - **Severe Discrepancy:** Despite title, README, and UI claims of "Privacy-Preserving Federated ECG Diagnostic System", **there is zero federated learning code implemented**.
   - `train_model.py` simply saves its centrally trained model under the name `ecg_federated_weighted_best.pth`.
   - `results/federated_weighted_results.csv` contains 5 static rows with validation accuracy of 63.04%, completely disconnected from the actual 96.62% model.
   - There is no client simulation, no data partitioning (IID or non-IID Dirichlet/pathological), no local client optimizer, no FedAvg aggregation function, and no communication round loop.
2. **Explainable AI (XAI) / Grad-CAM is Completely Missing:**
   - Despite project specifications, there is **no Grad-CAM, Integrated Gradients, or saliency map implementation** in the repository.
   - Searching for `cam`, `grad`, or `saliency` yields zero code.
   - The UI button labeled "Explain Conduction Disturbance" merely triggers a text prompt to the TF-IDF RAG chatbot.
3. **Synthetic vs. Real PTB-XL Dataset Misrepresentation:**
   - `DATASET_README.md` and `README.md` cite the PhysioNet PTB-XL database (Wagner et al., 2020) and Chapman-Shaoxing database as the source of the 7,500 records.
   - In reality, all data in `dataset/` were generated by `create_dataset.py` using synthetic Gaussian wave formulas and sinusoidal baseline wander.
   - While PTB-XL metadata (`ptbxl_database.csv`, `scp_statements.csv`) was found in the user's Downloads directory (`C:\Users\ani44\Downloads\`), the existing `.npy` files are purely synthetic approximations.
   - For a publication-standard paper, presenting synthetic data as clinical PTB-XL recordings would be considered academic fraud. The project must either:
     (a) Honestly describe the synthetic experimental benchmark and state its exact mathematical formulation, or  
     (b) Preprocess the actual PTB-XL clinical waveforms if available.
4. **RAG Component is Rudimentary:**
   - Uses TF-IDF lexical matching over two small text files (totaling < 7 KB).
   - Does not perform generative grounding (it is an extractive chunk stitcher).
   - Lacks traceable medical literature citations (DOIs, guidelines, peer-reviewed clinical cardiology papers).
   - Lacks quantifiable evaluation for retrieval relevance, faithfulness, and hallucination prevention.
5. **Architectural Comparison is Missing:**
   - Only a single model (`ECG_CNN_V3`) is implemented.
   - No ResNet1D, InceptionTime, or Transformer baselines exist for comparative study.

---

## 5. Potential Data Leakage, Label Problems, Preprocessing Inconsistencies & Evaluation Errors

1. **Patient Leakage Risk (in Synthetic Split):**
   - `create_dataset.py` creates 7,500 samples in a loop and performs `np.random.shuffle(indices)` before splitting 70/15/15.
   - Because the data was generated from a synthetic mathematical loop with 5.2% borderline frequency, the train, val, and test distributions are near-identical. Random record splitting does not simulate true patient-level generalization.
   - In real PTB-XL, multiple recordings belong to the same `patient_id`. Random splitting causes significant data leakage. PTB-XL provides an official `strat_fold` column (folds 1-8 train, fold 9 val, fold 10 test) specifically to prevent patient overlap.
2. **Multi-Label Diagnostic Superclasses in PTB-XL:**
   - In PTB-XL, a patient can have both `MI` and `CD` or `HYP` and `STTC`.
   - The existing project forces single-class mutual exclusivity (5 classes: CD, HYP, MI, NORM, STTC).
   - `create_dataset.py` assigns exactly one label per record. This oversimplifies the clinical reality where multi-label cardiac co-morbidities are frequent. This limitation must be explicitly documented and analyzed.
3. **Preprocessing Fitting Leakage:**
   - `create_dataset.py` applies per-record, per-lead standardization:
     `norm_sig = (full_sig - mean) / std`
   - While instance-level z-score normalization does not leak parameters across samples, fitting global scalar parameters across the entire dataset prior to splitting would be a leakage flaw. Fortunately, both `create_dataset.py` and `predict.py` use per-record lead-wise standardization.
4. **Label Smoothing in Evaluation:**
   - In `train_model.py`, `label_smoothing=0.04` was applied during training. This is standard regularization, but evaluation correctly uses un-smoothed hard argmax and softmax probabilities.
5. **Evaluation Metric Scope:**
   - Existing evaluation only calculates Accuracy, Macro F1, Weighted F1, and Confusion Matrix.
   - Missing: One-vs-Rest ROC-AUC curves, Precision-Recall curves, Macro Average AUROC, and confidence intervals across repeated seeds.

---

## 6. Existing Results That Can Be Independently Verified

| Metric / Benchmark | Value in Existing Logs | Independently Verified? | Evidence / Verification Method |
| :--- | :---: | :---: | :--- |
| Test Accuracy (`ECG_CNN_V3`) | 96.62% | **YES (on synthetic dataset)** | Evaluated via `tests/test_system.py` and `evaluate_model.py` across 1,125 samples in `X_test.npy`. |
| Test Macro Precision | 96.85% | **YES** | Matches `metrics.json` calculated on `X_test.npy`. |
| Test Macro Recall | 96.70% | **YES** | Matches `metrics.json` calculated on `X_test.npy`. |
| Test Macro F1-Score | 96.60% | **YES** | Matches `metrics.json` calculated on `X_test.npy`. |
| Model Parameter Count | 38,821 | **YES** | Verified via PyTorch tensor inspection. |
| Federated Round Log (`federated_weighted_results.csv`) | 63.04% Val Acc | **DISCREDITED** | Static placeholder table of 5 rounds; not generated by code present in repository. |
| Diagnostic Superclass Accuracy (CD) | 96.04% Recall | **YES** | Matches confusion matrix: 218/227 true CD detected. |
| Diagnostic Superclass Accuracy (HYP)| 95.61% Recall | **YES** | Matches confusion matrix: 218/228 true HYP detected. |
| Diagnostic Superclass Accuracy (MI) | 94.40% Recall | **YES** | Matches confusion matrix: 219/232 true MI detected. |
| Diagnostic Superclass Accuracy (NORM)| 100.00% Recall | **YES** | Matches confusion matrix: 203/203 true NORM detected. |
| Diagnostic Superclass Accuracy (STTC)| 97.45% Recall | **YES** | Matches confusion matrix: 229/235 true STTC detected. |

---

## 7. Prioritized Implementation Plan (Aligned with Rules 2 – 12)

### Phase 2: Data Integrity, Preprocessing, Splits & Reproducibility (Rule 2)
- Clearly distinguish and formalize both data pathways:
  1. The standardized 7,500-sample 12-lead benchmark dataset (with reproducible seeds and clean documentation of its synthetic physiological calibration).
  2. Integration of PTB-XL clinical dataset loader and metadata mapping from `ptbxl_database.csv` and `scp_statements.csv` using the official patient-wise 10-fold split (`strat_fold`).
- Implement a single, robust, reusable preprocessing pipeline (`src/preprocessing.py`) enforcing identical filtering, resampling, lead-order verification, and z-score standardization.
- Audit multi-label exclusion vs. single-label diagnostic superclasses and document clinical generalizability implications.

### Phase 3: Centralized Baseline Training & Rigorous Evaluation (Rule 3)
- Refactor training into a clean, reproducible module (`src/train_centralized.py`).
- Implement class-weighted cross-entropy loss, learning-rate scheduling, early stopping, and seed determinism.
- Generate full evaluation metrics: Macro/Weighted Precision, Recall, F1, per-class metrics, Confusion Matrix, One-vs-Rest ROC-AUC, PR-AUC, and confidence intervals across seeds.
- Export all configurations and metrics to machine-readable JSON/CSV files.

### Phase 4: Architectural Comparisons & Valid Hyperparameter Experiments (Rule 4)
- Implement comparative neural architectures under identical splits and evaluation protocols:
  1. `ECG_CNN_V3` (Baseline 1D CNN).
  2. `ResNet1D` (Residual 1D CNN with skip connections).
  3. `InceptionTime1D` / Multi-scale ConvNet for time-series ECG.
- Run validation-only tuning experiments (focal loss vs. class-weighted loss, data augmentations like physiological baseline wander and noise injection).
- Preserve test set untouched until model selection is frozen.

### Phase 5: Authentic Federated Learning Pipeline (Rule 5)
- Implement a fully functional, self-contained PyTorch Federated Learning engine (`src/federated/`):
  - Client simulator managing $K$ simulated clients (e.g., $K=5$ or $10$).
  - Client data partitioning supporting both:
    - **IID partitioning** (uniform class distribution).
    - **Non-IID partitioning** (Dirichlet label distribution $\alpha=0.5$ / pathological class skew).
  - Deterministic client assignment saved to disk.
  - Sample-weighted Federated Averaging (**FedAvg** aggregation: $w_{t+1} = \sum_{k} \frac{n_k}{N} w_{t+1}^k$).
  - Communication round loop with local epochs, local optimizer, client evaluation, and global validation logging.
  - Test set kept strictly untouched on the central server.

### Phase 6: Defensible Research Contribution: Imbalance-Aware Federated Learning (Rule 6)
- Formulate the research problem: In non-IID federated healthcare environments, client-specific class imbalance causes local gradient drift towards dominant classes, impairing detection of critical minority pathologies (e.g., MI and CD).
- Implement and benchmark an **Imbalance-Aware Federated Strategy** (e.g., Client-Weighted Focal Loss + Ratio-Aware Aggregation, or Federated Class-Frequency Re-weighting).
- Empirically compare under identical conditions:
  - Centralized Baseline.
  - Standard FedAvg (IID).
  - Standard FedAvg (Non-IID).
  - Imbalance-Aware FedAvg (Non-IID).
- Report macro F1, balanced accuracy, per-class recall, and communication convergence.

### Phase 7: Explainable AI (XAI) Implementation (Rule 7)
- Build a dedicated, verified Explainability engine (`src/explainability/`):
  - 1D Grad-CAM adapted for 12-lead 1D convolutional layers.
  - Integrated Gradients / Saliency maps.
  - Multi-lead visualization highlighting temporal attribution regions (P-wave, QRS complex, ST-segment, T-wave).
  - Sensitivity and stability sanity checks under controlled noise perturbations.

### Phase 8: Source-Grounded Medical RAG Pipeline (Rule 8)
- Overhaul `rag/` into a rigorous, verifiable medical retrieval system:
  - Curate authentic, licensed clinical reference documents (AHA/ACC/ESC clinical guidelines for ECG interpretation, STEMI/NSTEMI criteria, bundle branch blocks).
  - Traceable metadata: Title, guideline organization, year, section/page, DOI.
  - Semantic chunking with context preservation.
  - Retrieval engine with fallback refusal mechanism for low confidence/out-of-scope questions.
  - Standalone quantitative evaluation of retrieval relevance (Mean Reciprocal Rank, Precision@$k$).

### Phase 9: End-to-End System Integration (Rule 9)
- Upgrade Streamlit interface (`app.py`) to connect all verified components:
  - ECG input -> Preprocessing -> Classifier prediction & probabilities -> Grad-CAM attribution plot -> Grounded RAG explanation with citations.
  - Prominent academic research disclaimer.

### Phase 10: Experiment Management, Benchmarks & Research Paper Materials (Rules 10 – 12)
- Generate publication-ready figures, tables, confusion matrices, and ROC curves.
- Build comprehensive paper package in `paper/`:
  - `outline.md`, `abstract_draft.md`, `introduction.md`, `related_work.md`, `methodology.md`, `experimental_setup.md`, `results_and_discussion.md`, `limitations.md`, `references.bib`.
- Ensure clean code modularity, comprehensive test coverage, and documentation.
