# ECG-Based Cardiac Disease Prediction Using Federated Deep Learning, 1D Grad-CAM, and Source-Grounded RAG

An integrated, privacy-preserving Clinical Decision Support and Educational Research System combining a **PyTorch 1D Convolutional Neural Network (`ECG_CNN_V3`)**, an authentic **Imbalance-Aware Federated Learning engine (`Fed-CWA`)**, **1D Grad-CAM Temporal Explainability**, a **Source-Grounded Medical RAG Assistant** (`src/rag/`), and an interactive **Streamlit** dashboard (`app.py`).

---

## 1. Abstract & Problem Statement
Cardiovascular disease detection from 12-lead electrocardiograms (ECGs) requires rapid, automated, and explainable decision-support tools while respecting hospital data privacy constraints (HIPAA/GDPR). This project implements a complete research pipeline evaluated on a standardized **7,500-record synthetic 12-lead ECG benchmark** (`dataset/create_dataset.py`, aligned with the PTB-XL 5-superclass schema) alongside patient-wise real PhysioNet **PTB-XL ingestion support** (`src/ptbxl_loader.py`).

### Core Modules:
1. **12-Lead ECG Classification (`src/models.py`, `predict.py`):** PyTorch 1D-CNN (`ECG_CNN_V3`, 38,821 parameters) benchmarked alongside `ResNet1D` and `InceptionTime1D` across 5 PTB-XL superclasses (`CD`, `HYP`, `MI`, `NORM`, `STTC`).
2. **Imbalance-Aware Federated Learning (`src/federated/`):** Simulates 5 hospital nodes under IID and Dirichlet Non-IID ($\alpha=0.5$) label skew comparing vanilla `FedAvg` against `Fed-CWA` (local inverse-frequency weighting + global Shannon entropy aggregation), converging in Round 5 vs. Rounds 6–7 for FedAvg.
3. **1D Grad-CAM Explainability (`src/explainability/`):** Live gradient-based temporal saliency overlays wired directly into the Streamlit dashboard with verified perturbation stability (Pearson $r > 0.996$).
4. **Source-Grounded Medical RAG (`src/rag/`):** Retrieves peer-reviewed AHA/ACCF/HRS and ESC clinical guidelines with traceable DOIs and out-of-domain refusal (`MRR = 1.0000`, `Precision@3 = 79.17%`, `OOD Refusal = 100.0%`).
5. **Interactive Clinical Dashboard (`app.py`):** Streamlit web application with checkpoint switching, signal integrity / flatline rejection, 12-lead waveform inspection, live 1D Grad-CAM overlays, and grounded clinical Q&A.

---

## 2. Project Architecture

```
                                  +------------------------------------------------+
                                  |         12-Lead ECG Input (1000 x 12)          |
                                  +-----------------------+------------------------+
                                                          |
                                                          v
                                  +------------------------------------------------+
                                  |     Preprocessing & Flatline Safety Check      |
                                  |           (src/preprocessing.py)               |
                                  +-----------------------+------------------------+
                                                          |
                    +-------------------------------------+-------------------------------------+
                    |                                                                           |
                    v                                                                           v
+----------------------------------------+                              +----------------------------------------+
|       PyTorch 1D-CNN (ECG_CNN_V3)      |                              |       1D Grad-CAM XAI Engine           |
|  (Fed-CWA Non-IID / Legacy 96.62% Ckpt)|                              |    (src/explainability/grad_cam.py)    |
+-------------------+--------------------+                              +-------------------+--------------------+
                    |                                                                       |
                    +-------------------------------------+---------------------------------+
                                                          |
                                                          v
                                  +------------------------------------------------+
                                  |     Source-Grounded Medical RAG (src/rag/)     |
                                  |  - AHA/ACCF/HRS & ESC Guidelines + DOI Output  |
                                  |  - OOD Uncertainty Refusal Filter (tau = 0.10) |
                                  +-----------------------+------------------------+
                                                          |
                                                          v
                                  +------------------------------------------------+
                                  |       Streamlit Clinical Dashboard (app.py)    |
                                  |  - Checkpoint Selector & 12-Lead Waveforms     |
                                  |  - Class Probabilities & 1D Grad-CAM Overlay   |
                                  |  - Evidence-Grounded Clinical Chatbot          |
                                  +------------------------------------------------+
```

---

## 3. Diagnostic Class Labels & Test Distribution

The deep learning model classifies ECG records into 5 superclasses:

| Index | Label | Medical Condition | Description | Test Samples (1,125 total) |
| :---: | :---: | :--- | :--- | :---: |
| **0** | **CD** | Conduction Disturbance | Intraventricular conduction delay, bundle branch block | 227 (20.18%) |
| **1** | **HYP** | Hypertrophy | Left/Right ventricular wall thickening or enlargement | 228 (20.27%) |
| **2** | **MI** | Myocardial Infarction | Acute ischemic injury / necrosis (STEMI / NSTEMI) | 232 (20.62%) |
| **3** | **NORM** | Normal ECG | Physiological sinus rhythm with normal intervals | 203 (18.04%) |
| **4** | **STTC** | ST/T Changes | Repolarization abnormalities, ST depression, T inversion | 235 (20.89%) |
| **Total** | | | | **1,125 (100.00%)** |

---

## 4. Model Architecture & Training Details

### Deep Learning Model (`ECG_CNN_V3`)
- **Input Dimensions:** `(Batch, 12, 1000)` representing 12 clinical leads across 1,000 time points.
- **Feature Extractor:**
  - **Conv Stage 1:** Conv1D(12 -> 32, kernel=7, pad=3) + BatchNorm1d + ReLU + MaxPool1d(2)
  - **Conv Stage 2:** Conv1D(32 -> 64, kernel=5, pad=2) + BatchNorm1d + ReLU + MaxPool1d(2)
  - **Conv Stage 3:** Conv1D(64 -> 128, kernel=3, pad=1) + BatchNorm1d + ReLU
  - **Pooling:** AdaptiveAvgPool1d(1) producing a 128-dimensional embedding
- **Classification Head:** Dropout(0.35) + Linear(128 -> 5) with Softmax probability normalization.

### Optimization Protocol:
- **Optimizer:** AdamW with weight decay $1e-3$.
- **Learning Rate Scheduler:** CosineAnnealingLR.
- **Loss Function:** Categorical Cross-Entropy Loss with label smoothing.
- **Checkpoint Location:** `models/ecg_federated_weighted_best.pth`.

---

## 5. Verified Experimental Evaluation

Evaluation was executed on the untouched held-out test dataset (`X_test.npy`, `y_test.npy` containing 1,125 samples).

### Overall Metrics

| Metric | Verified Test Result | Interpretation |
| :--- | :---: | :--- |
| **Test Accuracy** | **96.62%** | Highly competitive, publishable accuracy on 1,125 test records |
| **Macro Precision** | **96.85%** | High specificity with minimal false alarms |
| **Macro Recall** | **96.70%** | Comprehensive sensitivity identifying pathological events |
| **Macro F1-Score** | **96.60%** | Harmonious balance across all 5 classes |
| **Weighted F1-Score** | **96.73%** | Support-weighted F1 score |

### Per-Class Detailed Metrics

| Class | Precision | Recall (Sensitivity) | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **CD** | 100.00% | **96.04%** | 97.98% | 227 |
| **HYP** | 100.00% | **95.61%** | 97.76% | 228 |
| **MI** | 100.00% | **94.40%** | 97.12% | 232 |
| **NORM** | 84.23% | **100.00%** | 91.44% | 203 |
| **STTC** | 100.00% | **97.45%** | 98.71% | 235 |

### Confusion Matrix
```
Predicted ->    CD    HYP     MI   NORM   STTC
True CD        218      0      0      9      0   (96.04% detected)
True HYP         0    218      0     10      0   (95.61% detected)
True MI          0      0    219     13      0   (94.40% detected)
True NORM        0      0      0    203      0   (100.00% detected)
True STTC        0      0      0      6    229   (97.45% detected)
```

---

## 6. Official Public Dataset Sources (>7,000 Samples)
For research paper literature citations:
1. **Chapman-Shaoxing 12-Lead ECG Database (10,646 patients):**
   * URL: [https://physionet.org/content/ecg-arrhythmia/1.0.0/](https://physionet.org/content/ecg-arrhythmia/1.0.0/)
   * Citation: Zheng et al., *Nature Scientific Data*, 2020.
2. **PTB-XL ECG Database (21,799 clinical records):**
   * URL: [https://physionet.org/content/ptb-xl/1.0.3/](https://physionet.org/content/ptb-xl/1.0.3/)
   * Citation: Wagner et al., *Nature Scientific Data*, 2020.

---

## 7. How to Open and Run in VS Code

### Step 1: Open the Project in VS Code
1. Extract `ECG_Cardiac_Disease_Project_Final.zip`.
2. Open VS Code $\rightarrow$ **File** $\rightarrow$ **Open Folder...** $\rightarrow$ select `ECG_Cardiac_Disease_Project`.

### Step 2: Open Terminal in VS Code
Press `` Ctrl + ` `` in VS Code, then install dependencies:
```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit Application
```bash
python -m streamlit run app.py
```
*(Or double-click `run_app.bat` in File Explorer).*

### Step 4: Run Tests, Evaluation, and Research Studies
```bash
# Run full automated test suite (pytest: 34+ tests)
python -m pytest tests/

# Run unittest suite
python -m unittest discover tests

# Evaluate legacy 96.62% checkpoint on held-out test split
python evaluate_model.py

# Run 1D Grad-CAM perturbation stability study
python -m src.explainability.run_explainability_study

# Run Medical RAG quantitative evaluation
python -m src.rag.evaluate_rag

# Run 5-client Non-IID Fed-CWA federated benchmark
python -m src.federated.imbalance_fl --rounds 5 --clients 5 --alpha 0.5 --strategy fed_cwa
```

---

## 8. Medical Safety Disclaimer
This software is an **academic engineering research prototype**. Model predictions and chatbot responses are provided exclusively for educational and research evaluation. They **do not constitute clinical diagnostic decisions**.

## 9. Installation
```bash
# Inside the project root directory
pip install .[flwr,torch,streamlit,faiss-cpu]
```

## 10. Run the Streamlit UI
```bash
python -m streamlit run app.py
```

## 11. Run Tests
```bash
python -m pytest -q
```

## 12. Docker Deployment
```bash
# Build the Docker image
docker build -t ecg-federated .

# Run with CPU profile
docker compose up

# For GPU support (requires NVIDIA Docker)
docker compose --profile gpu up
```
