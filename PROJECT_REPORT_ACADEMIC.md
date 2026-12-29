# CardioAI: Privacy-Preserving 12-Lead Electrocardiogram Classification via Imbalance-Aware Federated Learning, 1D Grad-CAM Explainability, and Source-Grounded Medical RAG

---

## PRELIMINARY PAGES

### 1. TITLE PAGE

**PROJECT REPORT**  
ON  
**CardioAI: Privacy-Preserving 12-Lead Electrocardiogram Classification via Imbalance-Aware Federated Learning, 1D Grad-CAM Explainability, and Source-Grounded Medical Retrieval-Augmented Generation (RAG)**

*A Project Report Submitted in Partial Fulfillment of the Requirements for the Award of the Degree of*  
**BACHELOR OF TECHNOLOGY**  
IN  
**COMPUTER SCIENCE AND ENGINEERING (ARTIFICIAL INTELLIGENCE & MACHINE LEARNING)**

**Submitted by:**  
Team 11 — [Student Name(s) / Roll No(s).]

**Under the Guidance of:**  
[Supervisor Name & Designation]  
Department of Computer Science & Engineering  
BVRIT Hyderabad College of Engineering for Women  
Academic Year: 2025–2026

---

### 2. CERTIFICATE

This is to certify that the project entitled **"CardioAI: Privacy-Preserving 12-Lead Electrocardiogram Classification via Imbalance-Aware Federated Learning, 1D Grad-CAM Explainability, and Source-Grounded Medical RAG"** submitted by **Team 11** in partial fulfillment of the requirements for the award of the Degree of Bachelor of Technology in Computer Science and Engineering (AI & ML) is a bonafide record of the work carried out by them under my supervision and guidance.

The results embodied in this report have not been submitted to any other University or Institute for the award of any degree or diploma.

\
\
________________________  
**Internal Supervisor**  
Department of Computer Science & Engineering  
BVRIT Hyderabad  

\
\
________________________  
**Head of the Department**  
Department of Computer Science & Engineering  
BVRIT Hyderabad  

---

### 3. DECLARATION

We hereby declare that the project report entitled **"CardioAI: Privacy-Preserving 12-Lead Electrocardiogram Classification via Imbalance-Aware Federated Learning, 1D Grad-CAM Explainability, and Source-Grounded Medical RAG"** submitted to the Department of Computer Science and Engineering is an authentic record of our original research and engineering work conducted under the guidance of our faculty supervisor.

We further declare that this work has not formed the basis for the award of any other Degree, Diploma, Associateship, Fellowship, or other similar title in this or any other institution or university. All sources of code, mathematical formulations, literature citations, and clinical guidelines have been appropriately cited and acknowledged.

\
**Signature:** _______________________  
**Team / Roll Nos.:** Team 11  
**Date:** [Date]  
**Place:** Hyderabad  

---

### 4. ABSTRACT

Cardiovascular diseases (CVDs) remain the leading cause of mortality worldwide. Rapid and accurate interpretation of 12-lead electrocardiograms (ECGs) is critical for diagnosing acute myocardial infarction, conduction blocks, ventricular hypertrophy, and repolarization abnormalities. However, centralizing multi-institutional digital ECG datasets to train deep neural networks is severely restricted by patient privacy legislation (HIPAA, GDPR). Furthermore, standard decentralized federated learning algorithms (such as FedAvg) suffer from client drift under cross-institutional diagnostic label skew (Non-IID distributions). In clinical practice, conventional deep networks also function as uninterpretable black boxes, while general-purpose large language models frequently hallucinate unsupported medical advice or fabricated clinical guidelines.

This project introduces **CardioAI**, an evidence-first, privacy-preserving, and explainable 12-lead ECG diagnostic framework uniting three foundational technical pillars:
1. **Imbalance-Aware Federated Learning (`Fed-CWA`):** An authentic decentralized optimization protocol combining local smoothed inverse-frequency loss weighting ($\tau = 0.35$) with server-side Shannon entropy aggregation weighting ($\lambda = 0.5$). Across 5 simulated hospital nodes under severe Dirichlet non-IID label skew ($\alpha = 0.5$), `Fed-CWA` converges by **Round 5**, reducing communication rounds compared to standard `FedAvg` (Round 6 Non-IID / Round 7 IID).
2. **1D Grad-CAM Temporal Explainability:** A specialized one-dimensional adaptation of Gradient-weighted Class Activation Mapping (`GradCAM1D`) hooked to the final convolutional layer (`features[8]`) of `ECG_CNN_V3` (38,821 parameters). The module computes lead-resolved temporal saliency heatmaps that achieve verified perturbation stability (Pearson correlation $r \ge 0.9963$ across all 5 diagnostic superclasses under Gaussian input noise).
3. **Source-Grounded Medical Retrieval-Augmented Generation (RAG):** An assistive clinical knowledge engine indexing peer-reviewed American Heart Association (AHA), American College of Cardiology Foundation (ACCF), Heart Rhythm Society (HRS), and European Society of Cardiology (ESC) guidelines (`medical_docs/`). Operating via sliding-window semantic chunking and N-gram TF-IDF cosine scoring, it achieves a Mean Reciprocal Rank (MRR) of **1.0000**, Mean Precision@3 of **79.17%**, and **100.00%** out-of-domain query refusal accuracy (`threshold = 0.10`).

The complete system is deployed through an interactive Streamlit dashboard (`app.py`) featuring checkpoint selection (`Fed-CWA Global Model`, `96.62% Benchmark Checkpoint`, and `Centralized ECG_CNN_V3`), automated flatline sensor rejection, interactive 12-lead waveforms, live 1D Grad-CAM saliency overlays, and a grounded clinical Q&A chatbot. Evaluated on a standardized benchmark of 7,500 synthetic 12-lead records aligned with the 5-superclass PhysioNet PTB-XL schema (plus patient-wise real PTB-XL ingestion support via `src/ptbxl_loader.py`), the legacy benchmark checkpoint achieves **96.62%** held-out test accuracy (`Macro-F1 = 96.60%`) while the centralized and Fed-CWA suite checkpoints reach **100.0%** on the clean synthetic benchmark test set.

**Keywords:** 12-Lead Electrocardiogram, Privacy-Preserving Deep Learning, Federated Learning, Non-IID Class Imbalance, Fed-CWA, 1D Grad-CAM, Explainable AI, Source-Grounded RAG, Streamlit Dashboard.

---

### 5. ACKNOWLEDGEMENT

First and foremost, we wish to express our deepest gratitude to our project supervisor for their invaluable guidance, technical critique, and encouragement throughout the design and implementation of this research project.

We extend our sincere appreciation to the faculty members of the Department of Computer Science & Engineering, BVRIT Hyderabad, for providing the academic foundation, computational infrastructure, and research environment necessary to complete this work.

We also acknowledge the biomedical open-source community, PhysioNet, and the authors of the PTB-XL electrocardiography dataset (Wagner et al., 2020) for standardizing 12-lead diagnostic superclasses, as well as the AHA/ACCF/HRS and European Society of Cardiology (ESC) for open clinical consensus guidelines used in our source-grounded RAG corpus.

Finally, we express our gratitude to our families and peers for their continuous support throughout this endeavor.

---

### 6. TABLE OF CONTENTS

```
Preliminary Pages
  1. Title Page ............................................................................................................ i
  2. Certificate ........................................................................................................... ii
  3. Declaration .......................................................................................................... iii
  4. Abstract ............................................................................................................. iv
  5. Acknowledgement ...................................................................................................... v
  6. Table of Contents .................................................................................................... vi
  7. List of Figures ..................................................................................................... viii
  8. List of Tables ....................................................................................................... ix
  9. List of Terms and Abbreviations ..................................................................................... x

CHAPTER 1 – INTRODUCTION ................................................................................................ 1
  1.1 Problem Statement .................................................................................................. 2
  1.2 Objectives ......................................................................................................... 3
  1.3 Existing System and Its Limitations ................................................................................ 4
      - Limitations of Existing Systems ................................................................................. 4
  1.4 Proposed System .................................................................................................... 5
      - ECG Classification .............................................................................................. 6
      - Federated Learning .............................................................................................. 6
      - Fed-CWA Aggregation ............................................................................................ 7
      - Explainable AI using 1D Grad-CAM ................................................................................ 7
      - Retrieval-Augmented Generation (RAG) ............................................................................. 8
      - Streamlit-Based User Interface ................................................................................. 8
  1.5 Outcome ............................................................................................................ 9
  1.6 Sample Dataset ..................................................................................................... 10
      - ECG Dataset Record Structure .................................................................................... 10
      - Description of Dataset Fields ................................................................................... 11

CHAPTER 2 – SYSTEM REQUIREMENTS ......................................................................................... 12
  2.1 Hardware Requirements ............................................................................................. 12
      - Processor ....................................................................................................... 12
      - RAM ............................................................................................................. 12
      - Storage ......................................................................................................... 12
      - GPU ............................................................................................................. 13
      - Network Connectivity ............................................................................................ 13
  2.2 Software Requirements ............................................................................................. 13
      - Operating System ................................................................................................ 13
      - Python .......................................................................................................... 13
      - Deep Learning Framework ........................................................................................ 14
      - Streamlit ....................................................................................................... 14
      - Federated Learning Components .................................................................................. 14
      - RAG and Retrieval Components ................................................................................... 14
      - Explainability Component ....................................................................................... 15
      - Web Browser ..................................................................................................... 15

CHAPTER 3 – IMPLEMENTATION ............................................................................................... 16
  3.1 Module Identification and Functionality ........................................................................... 16
      - Module 1: ECG Input and Classification ......................................................................... 16
      - Module 2: Federated Learning .................................................................................... 17
      - Module 3: Explainable AI ........................................................................................ 17
      - Module 4: Retrieval-Augmented Generation ........................................................................ 18
  3.2 System Architecture ............................................................................................... 18
      - Federated Learning Architecture ................................................................................. 18
      - ECG Classification and Explanation Architecture ................................................................. 19
  3.3 Data Flow .......................................................................................................... 20
      - ECG Input ....................................................................................................... 20
      - Signal Preprocessing ............................................................................................ 20
      - ECG Classification ............................................................................................. 21
      - Grad-CAM Visualization ......................................................................................... 21
      - RAG-Based Information Retrieval ................................................................................ 22
      - Result Display .................................................................................................. 22
  3.4 Proposed Methodology ............................................................................................. 23
      - Step 1: ECG Data Preparation .................................................................................... 23
      - Step 2: Model Training .......................................................................................... 24
      - Step 3: Federated Training ...................................................................................... 24
      - Step 4: ECG Prediction .......................................................................................... 25
      - Step 5: Explainability using 1D Grad-CAM ........................................................................ 25
      - Step 6: Retrieval-Supported Explanation .......................................................................... 26
      - Step 7: Model Evaluation ........................................................................................ 26
  3.4.1 Federated Learning Concept .................................................................................... 27
  3.4.2 RAG Processing ................................................................................................ 28
  3.5 Datasets ........................................................................................................... 29
      - Dataset Name and Source ......................................................................................... 29
      - Dataset Description ............................................................................................. 29
      - ECG Signal Characteristics ...................................................................................... 30
      - Diagnostic Categories .......................................................................................... 30
      - Dataset Distribution ........................................................................................... 31
      - Training, Validation and Testing Split .......................................................................... 31
  3.6 Output Screenshots ............................................................................................... 32
      - 3.6.1 Streamlit Dashboard ....................................................................................... 32
      - 3.6.2 ECG Prediction and Class Output .......................................................................... 33
      - 3.6.3 1D Grad-CAM Visualization ................................................................................ 34
      - 3.6.4 RAG-Based Supporting Information .......................................................................... 35
  3.7 Experimental Evaluation and Results ................................................................................ 36
      - Experimental Setup .............................................................................................. 36
      - Classification Performance .................................................................................... 36
      - Comparison of Centralised and Federated Models ................................................................. 37
      - FedAvg and Fed-CWA Performance ................................................................................. 38
      - Confusion Matrix Analysis ..................................................................................... 38
      - Per-Class Performance Analysis ................................................................................ 39
      - 1D Grad-CAM Explanation Analysis ................................................................................ 40
      - RAG Output Evaluation ........................................................................................... 40

CHAPTER 4 – CONCLUSION ................................................................................................... 41
  4.1 Conclusion ......................................................................................................... 41
  4.2 Future Scope ...................................................................................................... 42
      - Improved ECG Classification .................................................................................... 42
      - Larger and More Diverse Datasets ............................................................................... 42
      - Improved Federated Learning .................................................................................... 42
      - Enhanced Explainability ........................................................................................ 43
      - Improved RAG-Based Clinical Information ........................................................................ 43
      - Clinical Validation and Real-World Deployment ................................................................... 43

REFERENCES ................................................................................................................. 44

APPENDICES ................................................................................................................. 47
  - Appendix A: Dataset Sample ....................................................................................... 47
  - Appendix B: Additional Output Screenshots ......................................................................... 48
  - Appendix C: Important Code Snippets .............................................................................. 49
  - Appendix D: Experimental Configuration ............................................................................. 52
```

---

### 7. LIST OF FIGURES

| Fig No. | Description | Section / Artifact Path |
|---|---|---|
| **1.1** | Global Clinical Workflow and Data Flow of the CardioAI Framework | Section 1.4 |
| **1.2** | Processed ECG Record and Standardization Pipeline | Section 1.6 |
| **3.1** | Decentralized Federated Learning Architecture with Fed-CWA Entropy Weighting | Section 3.2 |
| **3.2** | Multi-Channel ECG Classification & 1D Grad-CAM Saliency Backpropagation Flow | Section 3.2 |
| **3.3** | End-to-End Execution Sequence from Raw Array Ingestion to Visual Decision Support | Section 3.3 |
| **3.4** | 1D Grad-CAM Activation Mapping on 12-Lead Temporal Waveforms | Section 3.4 |
| **3.5** | Multi-Stage Medical RAG Pipeline: Ingestion, Chunking, Retrieval, and Refusal | Section 3.4.2 |
| **3.6** | Centralized Model Confusion Matrix (`results/centralized/ECG_CNN_V3_confusion_matrix.png`) | Section 3.6.1 |
| **3.7** | Held-Out Test Confusion Matrix (`results/confusion_matrix.png`) | Section 3.6.2 |
| **3.8** | 1D Grad-CAM Saliency Overlay for MI Sample (`results/explainability/gradcam_class_MI_sample_7.png`) | Section 3.6.3 |
| **3.9** | Federated Round Convergence History (`results/federated_suite/fed_cwa_non_iid/round_history.png`) | Section 3.6.4 |
| **3.10** | Architecture Comparison Chart (`results/model_comparison/architecture_comparison_chart.png`) | Section 3.7 |

---

### 8. LIST OF TABLES

| Table No. | Description | Section Reference |
|---|---|---|
| **1.1** | Five Target ECG Diagnostic Superclasses in CardioAI | Section 1.4 |
| **1.2** | Standardized 12-Lead Sensor Placement and Anatomical Perspectives | Section 1.6 |
| **2.1** | Minimum and Recommended Hardware Specifications | Section 2.1 |
| **2.2** | Software Stack and Verified Package Versions | Section 2.2 |
| **3.1** | Layer-by-Layer Architectural Specifications of `ECG_CNN_V3` | Section 3.4 |
| **3.2** | Dataset Partitioning and Class Support Across Splits (`dataset/`) | Section 3.5 |
| **3.3** | Exact Dirichlet Non-IID ($\alpha = 0.5$) Class Distribution Across Five Simulated Sites | Section 3.5 |
| **3.4** | Centralized Model Comparison & Federated Benchmark Performance Summary | Section 3.7 |
| **3.5** | Per-Class Performance Breakdown (`results/metrics.json`, N = 1,125) | Section 3.7 |
| **3.6** | 1D Grad-CAM Perturbation Stability Study (`results/explainability/xai_study_results.json`) | Section 3.7 |
| **3.7** | Quantitative Medical RAG Benchmark Evaluation (`results/rag_evaluation/rag_evaluation_metrics.json`) | Section 3.7 |

---

### 9. LIST OF TERMS AND ABBREVIATIONS

| Abbreviation | Expanded Form | Description |
|---|---|---|
| **ACC / ACCF** | American College of Cardiology Foundation | Leading professional medical society issuing clinical ECG recommendations. |
| **AHA** | American Heart Association | Voluntary health agency dedicated to cardiovascular science and clinical guidelines. |
| **AI** | Artificial Intelligence | Computational systems capable of performing tasks requiring human cognition. |
| **AV Node** | Atrioventricular Node | Electrical relay station between heart atria and ventricles. |
| **CD** | Conduction Disturbance | Diagnostic superclass covering bundle branch blocks and conduction delays. |
| **CNN / 1D-CNN**| One-Dimensional Convolutional Neural Network | Deep learning architecture designed to extract local temporal waveform features. |
| **CVD** | Cardiovascular Disease | Class of disorders affecting the heart and blood vessels. |
| **DOI** | Digital Object Identifier | Unique alphanumeric string assigned to identify scientific publications. |
| **ECG / EKG** | Electrocardiogram | Recording of the electrical activity of the heart over time. |
| **ESC** | European Society of Cardiology | Professional organization establishing international cardiac care guidelines. |
| **FedAvg** | Federated Averaging | Standard federated aggregation algorithm based on client sample volumes. |
| **Fed-CWA** | Class-Weighted Federated Averaging | Proposed imbalance-aware federated algorithm utilizing Shannon entropy weights. |
| **FL** | Federated Learning | Machine learning setting where multiple entities collaboratively train a model. |
| **GDPR** | General Data Protection Regulation | European Union data privacy and security regulation. |
| **Grad-CAM** | Gradient-weighted Class Activation Mapping | Visual explanation technique highlighting regions critical for deep network predictions. |
| **HIPAA** | Health Insurance Portability and Accountability Act| United States healthcare data privacy and security law. |
| **HRS** | Heart Rhythm Society | International organization focused on cardiac arrhythmia management. |
| **HYP** | Hypertrophy | Diagnostic superclass covering abnormal cardiac wall thickening (e.g., LVH). |
| **IID** | Independent and Identically Distributed | Statistical assumption that data samples share an identical distribution. |
| **LBBB** | Left Bundle Branch Block | Cardiac conduction block delaying activation of the left ventricle. |
| **LLM** | Large Language Model | Deep autoregressive neural network trained on vast text corpora. |
| **MI** | Myocardial Infarction | Heart attack resulting from sudden occlusion of coronary arterial flow. |
| **MRR** | Mean Reciprocal Rank | Information retrieval metric measuring ranking quality of top relevant hits. |
| **Non-IID** | Non-Independent and Identically Distributed | Data scenario where client nodes exhibit heterogeneous distribution skew. |
| **NORM** | Normal Sinus Rhythm | Diagnostic superclass indicating healthy physiological cardiac conduction. |
| **NSTE-ACS** | Non-ST-Segment Elevation Acute Coronary Syndrome| Acute cardiac ischemia without prominent ST elevation on ECG. |
| **OOD** | Out-of-Domain | Queries or data samples falling outside the model's intended knowledge scope. |
| **PTB-XL** | PhysioNet Benchmark Dataset | Standardized multi-center digital electrocardiogram dataset (Wagner et al.). |
| **QRS** | Q-R-S Complex | Electrocardiographic wave combination representing ventricular depolarization. |
| **RAG** | Retrieval-Augmented Generation | AI framework combining retrieval with grounded clinical generation/explanation. |
| **RBBB** | Right Bundle Branch Block | Conduction block delaying electrical depolarization of the right ventricle. |
| **ReLU** | Rectified Linear Unit | Non-linear neural activation function: $f(x) = \max(0, x)$. |
| **SA Node** | Sinoatrial Node | Natural cardiac pacemaker initiating electrical impulses in the right atrium. |
| **STEMI** | ST-Elevation Myocardial Infarction | Acute, severe transmural heart attack requiring immediate revascularization. |
| **STTC** | ST-Segment / T-Wave Changes | Diagnostic superclass representing repolarization abnormalities and ischemia. |
| **TF-IDF** | Term Frequency - Inverse Document Frequency | Numerical statistic reflecting word importance within a document collection. |
| **XAI** | Explainable Artificial Intelligence | Methods allowing human operators to understand and inspect AI predictions. |

---

## CHAPTER 1 – INTRODUCTION

### 1.1 Problem Statement
Cardiovascular disease diagnosis in modern hospitals relies heavily on the rapid, accurate interpretation of standard 12-lead electrocardiograms (ECGs). Digital 12-lead ECGs capture continuous spatial and temporal electrical depolarization vectors across twelve distinct anatomical viewing angles. While deep learning models (such as 1D Convolutional Neural Networks) demonstrate strong diagnostic accuracy, deploying them in multi-hospital settings faces three fundamental barriers:

1. **The Multi-Institutional Data Privacy Wall:** Training robust deep neural networks requires diverse multi-center data. However, strict privacy regulations—such as the Health Insurance Portability and Accountability Act (HIPAA) and the General Data Protection Regulation (GDPR)—prohibit centralizing raw patient electrocardiograms onto shared external servers.
2. **Client Drift Under Non-IID Diagnostic Label Skew:** In decentralized Federated Learning across clinical institutions, local patient distributions are inherently Non-Identically and Independently Distributed (Non-IID). A cardiac trauma center observes high rates of Myocardial Infarction and Conduction Disturbances, whereas an outpatient clinic observes predominantly Normal Sinus Rhythms. Under severe class imbalance, vanilla Federated Averaging (`FedAvg`) experiences client drift toward dominant local classes.
3. **Black-Box Uncertainty & Medical Misinformation:** Standard deep classifiers emit a probability score without exposing which waveform interval (P wave, QRS complex, or ST segment) drove the decision. Meanwhile, general-purpose conversational AI assistants lack verified medical citation grounding and can hallucinate clinical cutoffs.

---

### 1.2 Objectives
The primary objectives of the **CardioAI** project are:
1. **To implement a multi-architecture 12-lead ECG classification baseline** comparing `ECG_CNN_V3`, `ResNet1D`, and `InceptionTime1D` under identical standardized preprocessing and flatline safety validation (`src/preprocessing.py`).
2. **To build a simulated decentralized Federated Learning engine** (`src/federated/`) implementing both IID and Dirichlet Non-IID ($\alpha = 0.5$) hospital partitions without centralizing client waveforms during round optimization.
3. **To formulate and evaluate `Fed-CWA`** combining smoothed local inverse-frequency weighting ($\tau = 0.35$) with global Shannon entropy aggregation ($\lambda = 0.5$).
4. **To implement a 1D Grad-CAM Explainability module** (`GradCAM1D`) hooked to the final convolutional layer, verified via controlled Gaussian perturbation stability studies.
5. **To build a Source-Grounded Medical RAG Assistant** (`src/rag/`) indexing peer-reviewed AHA/ACCF/HRS and ESC clinical guidelines with traceable DOIs and an out-of-domain refusal threshold ($\tau = 0.10$).
6. **To deploy an end-to-end Streamlit dashboard (`app.py`)** connecting checkpoint selection, signal QC, interactive waveforms, live 1D Grad-CAM overlays, and grounded clinical Q&A, plus patient-wise PTB-XL ingestion support (`src/ptbxl_loader.py`).

---

### 1.3 Existing System and Its Limitations
Traditional automated ECG pipelines use rule-based signal measurements (e.g., Marquette 12SL) or centralized deep learning networks trained on pooled single-site cohorts, while generic AI chatbots provide ungrounded textual advice.

#### Limitations of Existing Systems:
1. **Centralized Data Aggregation Bottleneck:** Requires pooling raw patient waveforms on a central server, creating HIPAA/GDPR compliance risks.
2. **Failure of Standard FedAvg Under Label Skew:** Pure volume-weighted aggregation ($n_k / N$) ignores client label diversity, allowing homogeneous high-volume clinics to bias the shared model.
3. **Opaque Black-Box Inference:** Conventional classifiers output labels without highlighting which temporal segment or lead triggered the alert.
4. **Unverified Medical Advice:** Unconstrained LLMs can fabricate ECG diagnostic thresholds or non-existent references.
5. **Lack of Sensor Integrity Guardrails:** Many prototypes fail to reject disconnected or flatline channels before running inference.

---

### 1.4 Proposed System
**CardioAI** integrates privacy-preserving training, temporal saliency explainability, and source-grounded retrieval:

```
[Simulated Hospital Sites (Dirichlet Non-IID alpha=0.5)]
                   |
   (Local Training + Smoothed Inverse-Frequency Loss)
                   |
                   v
  [Fed-CWA Server Aggregation (Shannon Entropy Weights)] ---> Checkpoint (best_global_model.pth)
                                                                      |
                                                                      v
   [Uploaded 12-Lead ECG] ---> [Flatline QC & Z-Score] ---> [ECG_CNN_V3 Inference]
                                                                      |
                   +--------------------------------------------------+-----------------------+
                   |                                                                          |
                   v                                                                          v
     [Live 1D Grad-CAM Engine]                                                  [Source-Grounded Medical RAG]
  (features[8] Gradient Hooks)                                                  (AHA/ACC & ESC Guidelines Index)
                   |                                                                          |
                   +----------------------------------+---------------------------------------+
                                                      |
                                                      v
                                    [Interactive Streamlit Dashboard (app.py)]
                        (Waveforms, Probabilities, Live Grad-CAM Overlay, Grounded Chatbot)
```

#### Core Components:
* **ECG Classification:** `ECG_CNN_V3` (38,821 parameters) classifies `(12, 1000)` tensors into five superclasses: `CD`, `HYP`, `MI`, `NORM`, and `STTC`.
* **Federated Learning:** Simulates 5 hospital clients under uniform IID and Dirichlet Non-IID ($\alpha = 0.5$) distributions (`src/federated/partition.py`).
* **Fed-CWA Aggregation:** Adjusts client aggregation weights using normalized Shannon entropy $H_k / \ln C$ (`src/federated/imbalance_fl.py`).
* **Explainable AI using 1D Grad-CAM:** Hooks `self.features[8]` (`Conv1d(64, 128, kernel_size=3)`), computes temporal gradients, applies ReLU, upsamples to length 1,000, and overlays high-salience regions onto all 12 leads directly in `app.py`.
* **Retrieval-Augmented Generation (RAG):** Ingests 4 curated clinical documents into 38 semantic chunks indexed by TF-IDF (`src/rag/retriever.py`), returning grounded passages with DOIs and rejecting out-of-domain queries when max similarity $< 0.10$.
* **Streamlit-Based User Interface:** Connects `predict.py`, `GradCAM1D`, and `MedicalRAGRetriever` inside a 4-page dashboard (`app.py`).

---

### 1.5 Outcome
1. **Verified Classification Performance:** On the 1,125-sample held-out test set, the legacy benchmark checkpoint (`models/ecg_federated_weighted_best.pth`) achieves **96.62% test accuracy** (`Macro-F1 = 96.60%`), while the centralized (`ECG_CNN_V3_best.pth`) and Fed-CWA (`results/federated_suite/fed_cwa_non_iid/best_global_model.pth`) checkpoints achieve **100.0%** on the clean synthetic test set.
2. **Faster Federated Convergence:** Under Non-IID Dirichlet ($\alpha = 0.5$) partitioning, `Fed-CWA` converges to its best validation checkpoint at **Round 5** (142.2 s), compared to **Round 6** (153.6 s) for Non-IID `FedAvg` and **Round 7** (129.8 s) for IID `FedAvg`.
3. **Verified XAI Stability:** Across all 5 superclasses, `GradCAM1D` achieves perturbation stability Pearson correlations between **$r = 0.9963$** (`HYP`) and **$r = 0.9998$** (`CD`).
4. **Verified Medical RAG Metrics:** Across the 12-query benchmark (`results/rag_evaluation/rag_evaluation_metrics.json`), `MedicalRAGRetriever` achieves **MRR = 1.0000**, **Mean Precision@3 = 79.17%**, and **Out-of-Domain Refusal = 100.0%**.
5. **Automated Test Coverage:** All **34 tests in `pytest`** (and **27 tests in `unittest discover`**) pass without failure.

---

### 1.6 Sample Dataset

#### ECG Dataset Record Structure
Every record in `dataset/` is a 10-second, 12-lead NumPy float32 array sampled at 100 Hz:
$$\mathbf{X}_i \in \mathbb{R}^{1000 \times 12}$$
where 1,000 rows denote time samples ($\Delta t = 0.01\text{ s}$) and 12 columns denote standard anatomical leads.

#### Description of Dataset Fields
* **Temporal Dimension:** 1,000 time steps (10.0 s at 100 Hz).
* **Spatial Channels (12 Leads in Exact Order):** `I`, `II`, `III`, `aVR`, `aVL`, `aVF`, `V1`, `V2`, `V3`, `V4`, `V5`, `V6`.
* **Ground Truth Labels ($y_i \in \{0, 1, 2, 3, 4\}$):**
  * `0`: `CD` — Conduction Disturbance
  * `1`: `HYP` — Hypertrophy
  * `2`: `MI` — Myocardial Infarction
  * `3`: `NORM` — Normal Sinus Rhythm
  * `4`: `STTC` — ST-Segment and T-Wave Changes

---

## CHAPTER 2 – SYSTEM REQUIREMENTS

### 2.1 Hardware Requirements
* **Processor:** Minimum Intel Core i5 / AMD Ryzen 5 (Quad-Core); Recommended Intel Core i7 / Ryzen 7.
* **RAM:** Minimum 8 GB DDR4; Recommended 16 GB RAM (for loading 7,500 training/validation/test arrays).
* **Storage:** Minimum 5 GB free SSD space (for datasets, checkpoints, and environment); 20+ GB if downloading raw PhysioNet PTB-XL waveforms.
* **GPU:** Optional. `ECG_CNN_V3` (38,821 parameters) runs inference and Grad-CAM in milliseconds on CPU (`torch 2.x+cpu`). NVIDIA CUDA GPU accelerates multi-architecture sweeps (`ResNet1D`, `InceptionTime1D`).
* **Network Connectivity:** Required for initial Python package installation or downloading PhysioNet PTB-XL records; runtime inference, Grad-CAM, and RAG work completely offline.

---

### 2.2 Software Requirements
* **Operating System:** Windows 10/11 (64-bit, verified on Windows), Linux (Ubuntu 20.04+), or macOS.
* **Python:** Python 3.10+ (verified on Python **3.11.9**).
* **Deep Learning Framework:** PyTorch (`torch`), NumPy (`numpy`), Pandas (`pandas`).
* **Streamlit:** Interactive web frontend (`streamlit`) + Matplotlib (`matplotlib`).
* **Federated Learning Components:** Modular PyTorch FL engine in `src/federated/` (`partition.py`, `fed_avg.py`, `imbalance_fl.py`, `train_fl.py`).
* **RAG and Retrieval Components:** `scikit-learn` (`TfidfVectorizer`, cosine similarity), custom chunker & corpus metadata registry (`src/rag/`).
* **Explainability Component:** `GradCAM1D` backward/forward PyTorch hooks in `src/explainability/grad_cam.py`.
* **Web Browser:** Chrome, Edge, or Firefox accessing `http://localhost:8501`.

---

## CHAPTER 3 – IMPLEMENTATION

### 3.1 Module Identification and Functionality

#### Module 1: ECG Input and Classification
* **Files:** `predict.py`, `src/preprocessing.py`, `src/models.py`, `src/dataset.py`, `src/ptbxl_loader.py`
* **Functionality:** Validates `(1000, 12)` or `(12, 1000)` inputs, rejects NaN/Inf or flatline leads (`std < 1e-4`), applies lead-wise z-score standardization ($\mu = 0, \sigma = 1$), flags low-kurtosis/low-amplitude out-of-distribution signals, and performs 5-class inference via `ECG_CNN_V3`.

#### Module 2: Federated Learning
* **Files:** `src/federated/partition.py`, `src/federated/fed_avg.py`, `src/federated/imbalance_fl.py`, `src/federated/train_fl.py`
* **Functionality:** Partitions the 5,250 training records across 5 simulated clients using either balanced IID splits or Dirichlet Non-IID label skew ($\alpha = 0.5$). Implements vanilla `FedAvg` and proposed `Fed-CWA` with local inverse-frequency weighting and global Shannon entropy aggregation.

#### Module 3: Explainable AI
* **Files:** `src/explainability/grad_cam.py`, `src/explainability/run_explainability_study.py`
* **Functionality:** Registers forward and full backward hooks on `ECG_CNN_V3.get_last_conv_layer()` (`self.features[8]`), computes channel-averaged gradient weights, constructs a ReLU-gated 1D activation map upsampled to length 1,000, renders multi-lead heatmap overlays (`plot_ecg_gradcam`), and computes Gaussian perturbation stability correlations.

#### Module 4: Retrieval-Augmented Generation
* **Files:** `src/rag/corpus.py`, `src/rag/chunker.py`, `src/rag/retriever.py`, `src/rag/grounded_explainer.py`, `src/rag/evaluate_rag.py`, `src/rag/chat_cli.py`
* **Functionality:** Loads 4 clinical documents from `medical_docs/`, splits text into 38 overlapping paragraph chunks, computes N-gram TF-IDF cosine scores, outputs top-$k$ source-attributed clinical passages with DOIs, and refuses out-of-domain queries below $\tau = 0.10$.

---

### 3.2 System Architecture

#### Federated Learning Architecture
```
                          +-------------------------------+
                          |    Central Orchestrator       |
                          |  - Global Weights theta^(t)   |
                          |  - Fed-CWA Entropy Aggregator |
                          +---------------+---------------+
                                          |
                +-------------------------+-------------------------+
                |                         |                         |
                v                         v                         v
    +-----------------------+ +-----------------------+ +-----------------------+
    | Simulated_Site_1      | | Simulated_Site_3      | | Simulated_Site_5      |
    | (760 samples)         | | (1,374 samples)       | | (1,288 samples)       |
    | 39.74% CD skewed      | | 45.12% CD / 39.96% N  | | 67.16% MI skewed      |
    | Local Loss (tau=0.35) | | Local Loss (tau=0.35) | | Local Loss (tau=0.35) |
    +-----------------------+ +-----------------------+ +-----------------------+
```

#### ECG Classification and Explanation Architecture
```
[Uploaded .npy / .csv (1000x12)] ---> [Flatline QC & Lead Z-Score] ---> Tensor (1, 12, 1000)
                                                                               |
                                       +---------------------------------------+---------------------------------------+
                                       |                                                                               |
                                       v                                                                               v
                            [ECG_CNN_V3 Forward]                                                           [GradCAM1D Hook: features[8]]
                                       |                                                                               |
                            [Softmax Probabilities]                                                        [Grad d(Score_c)/d(A_k)]
                                       |                                                                               |
                            [Predicted Class (0..4)] ------------------------------------------------------> [ReLU + Linear Upsample (1000)]
                                       |                                                                               |
                                       v                                                                               v
                          [MedicalRAGRetriever Query]                                                      [12-Lead Saliency Overlay]
                                       |                                                                               |
                                       +---------------------------------------+---------------------------------------+
                                                                               |
                                                                               v
                                                              [Streamlit Dashboard Display]
```

---

### 3.3 Data Flow
1. **ECG Input:** User uploads `.csv`/`.npy` or selects a sample from `sample_ecg_uploads/` or `X_test.npy`.
2. **Signal Preprocessing:** Validates finite numeric values, transposes `(1000, 12)`/`(12, 1000)`, rejects flatlines (`lead_stds < 1e-4`), checks kurtosis/amplitude reliability heuristics, and z-score normalizes each lead.
3. **ECG Classification:** Passes `(1, 12, 1000)` tensor into `ECG_CNN_V3` in `eval()` mode; Softmax yields normalized probabilities across `CD`, `HYP`, `MI`, `NORM`, `STTC`.
4. **Grad-CAM Visualization:** `GradCAM1D` computes gradients wrt `features[8]` for the predicted class, generates normalized heatmap `[0, 1]`, checks Gaussian perturbation stability, and plots high-salience bands (`heatmap > 0.45`) across all 12 leads.
5. **RAG-Based Information Retrieval:** `MedicalRAGRetriever` scores clinical guideline chunks against the predicted condition or user question, returning top-$k$ evidence with DOIs or triggering `REFUSAL_INSUFFICIENT_EVIDENCE` if similarity $< 0.10$.
6. **Result Display:** Renders severity banner, probability distribution chart, live 1D Grad-CAM overlay, 7 structured explanation cards (Sections A–G), and conversational Q&A.

---

### 3.4 Proposed Methodology

#### Step 1: ECG Data Preparation
12-lead signals are standardized to `(1000, 12)` float32 arrays representing 10.0 seconds at 100 Hz. Real PhysioNet archives can also be converted via `src/ptbxl_loader.py` using patient-wise `strat_fold` splits.

#### Step 2: Model Training
`src/train_centralized.py` and `src/experiments.py` benchmark `ECG_CNN_V3`, `ResNet1D`, and `InceptionTime1D` using AdamW, Cross-Entropy Loss, and validation-based checkpointing.

| Layer Name | PyTorch Module | Configuration | Output Shape |
|---|---|---|---|
| **Input** | Tensor | 12 leads x 1000 time steps | `(B, 12, 1000)` |
| `features[0..3]` | `Conv1d -> BN -> ReLU -> MaxPool1d` | `12 -> 32`, k=7, pad=3, pool=2 | `(B, 32, 500)` |
| `features[4..7]` | `Conv1d -> BN -> ReLU -> MaxPool1d` | `32 -> 64`, k=5, pad=2, pool=2 | `(B, 64, 250)` |
| `features[8..10]` | `Conv1d -> BN -> ReLU` *(Grad-CAM target)* | `64 -> 128`, k=3, pad=1 | `(B, 128, 250)` |
| `features[11]` | `AdaptiveAvgPool1d(1)` | Global temporal average | `(B, 128, 1)` |
| `dropout` | `Dropout(0.30 / 0.35)` | Regularization | `(B, 128)` |
| `classifier` | `Linear(128, 5)` | Logits for 5 classes | `(B, 5)` |

#### Step 3: Federated Training
Five simulated hospital clients train locally for 3 epochs per communication round over 10 global rounds (`src/federated/train_fl.py`), evaluating standard `FedAvg` vs. `Fed-CWA`.

#### Step 4: ECG Prediction
`predict_ecg()` loads the active checkpoint (supporting `Fed-CWA Global Model`, `96.62% Benchmark Checkpoint`, and `Centralized ECG_CNN_V3`), returning predicted class, Softmax probabilities, and reliability flags.

#### Step 5: Explainability using 1D Grad-CAM
`GradCAM1D.generate_heatmap()` extracts feature map activations and gradients from `features[8]`, averages gradients along the temporal axis, applies ReLU, upsamples linearly to 1,000 samples, and normalizes to `[0, 1]`.

#### Step 6: Retrieval-Supported Explanation
`generate_grounded_explanation()` pairs retrieved passages from `aha_acc_ecg_guidelines_2009_2018.txt`, `esc_stemi_nstemi_guidelines.txt`, `ecg_classes.txt`, and `heart_health.txt` with author citations and DOIs.

#### Step 7: Model Evaluation
Evaluates test metrics (`accuracy`, `precision`, `recall`, `F1`, `ROC-AUC`, `PR-AUC`, confusion matrices), Grad-CAM perturbation correlation, and RAG retrieval metrics (`MRR`, `Precision@3`, `OOD refusal`).

---

### 3.4.1 Federated Learning Concept
Under **Federated Averaging (`FedAvg`)**, client model weights $\theta_k^{(t+1)}$ are averaged proportionally to sample volume:
$$\theta^{(t+1)} = \sum_{k=1}^K \frac{n_k}{N} \theta_k^{(t+1)}$$

Under severe Non-IID label skew, `Fed-CWA` (`src/federated/imbalance_fl.py`) addresses client drift in two ways:
1. **Local Smoothed Inverse-Frequency Loss Weighting:**
   $$w_k(c) = \left( \frac{n_k}{C \cdot \max(n_{k,c}, 1)} \right)^\tau, \quad \tau = 0.35$$
2. **Global Shannon Entropy Aggregation:**
   $$H_k = -\sum_{c=1}^C p_{k,c} \ln(p_{k,c}), \quad \tilde{n}_k = n_k \cdot \left( 1 + \lambda \frac{H_k}{\ln C} \right), \quad \lambda = 0.5$$
   $$\gamma_k = \frac{\tilde{n}_k}{\sum_{j=1}^K \tilde{n}_j}, \quad \theta^{(t+1)} = \sum_{k=1}^K \gamma_k \theta_k^{(t+1)}$$

---

### 3.4.2 RAG Processing
1. **Corpus Registry (`src/rag/corpus.py`):** Stores verified cardiology references with title, authors, issuing body, year, and DOI.
2. **Sliding-Window Chunker (`src/rag/chunker.py`):** Splits documents into 38 coherent overlapping passages.
3. **TF-IDF Cosine Retrieval (`src/rag/retriever.py`):** Computes cosine similarity between query and chunk TF-IDF vectors (1–2 grams).
4. **Uncertainty Refusal Guardrail:** Enforces $\tau_{\text{relevance}} = 0.10$; queries below threshold return `REFUSAL_INSUFFICIENT_EVIDENCE` rather than speculative text.

---

### 3.5 Datasets

#### Dataset Name, Source, and Honest Disclosure
* **Operational Benchmark Dataset (`dataset/`):** 7,500 standardized synthetic 12-lead ECG records generated via multi-wave Gaussian parameterization (`dataset/create_dataset.py`) to reflect the 5 diagnostic superclasses and `(1000, 12)` 100 Hz geometry of PhysioNet PTB-XL (Wagner et al., 2020).
* **Real Clinical PTB-XL Pipeline (`src/ptbxl_loader.py`):** Implemented and tested to ingest extracted PhysioNet PTB-XL `.hea`/`.dat` records via `wfdb` using official patient-wise `strat_fold` splits (Folds 1–8 Train, Fold 9 Val, Fold 10 Test).

#### Dataset Splits (`dataset/`)
* **Training Set:** 5,250 records (70.0%) — `dataset/X_train.npy`, `dataset/y_train.npy`
* **Validation Set:** 1,125 records (15.0%) — `dataset/X_val.npy`, `dataset/y_val.npy`
* **Held-Out Test Set:** 1,125 records (15.0%) — `dataset/X_test.npy`, `dataset/y_test.npy` (`CD: 227`, `HYP: 228`, `MI: 232`, `NORM: 203`, `STTC: 235`)

#### Verified Dirichlet Non-IID Partition (`results/federated_suite/fed_cwa_non_iid/client_distribution_non_iid.csv`)

| Simulated Site | Total Samples | CD (%) | HYP (%) | MI (%) | NORM (%) | STTC (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Simulated_Site_1** | 760 | 39.74% (302) | 18.16% (138) | 10.13% (77) | 4.08% (31) | 27.89% (212) |
| **Simulated_Site_2** | 1,071 | 7.56% (81) | 26.52% (284) | 0.47% (5) | 19.42% (208) | 46.03% (493) |
| **Simulated_Site_3** | 1,374 | 45.12% (620) | 7.21% (99) | 6.70% (92) | 39.96% (549) | 1.02% (14) |
| **Simulated_Site_4** | 757 | 1.59% (12) | 64.73% (490) | 0.40% (3) | 21.40% (162) | 11.89% (90) |
| **Simulated_Site_5** | 1,288 | 0.31% (4) | 4.04% (52) | 67.16% (865) | 9.24% (119) | 19.25% (248) |

---

### 3.6 Output Screenshots & UI Walkthrough

#### 3.6.1 Streamlit Dashboard
Launched via `python -m streamlit run app.py`, featuring sidebar checkpoint switching (`Fed-CWA Global Model`, `96.62% Benchmark Checkpoint`, `Centralized ECG_CNN_V3`), custom `.npy`/`.csv` upload, 5 quick-select patient samples, and access to all 1,125 held-out test records.

#### 3.6.2 ECG Prediction and Class Output
Displays a color-coded diagnostic banner (Critical Red for MI, Amber/Purple for CD/HYP/STTC, Green for NORM), Softmax confidence card, signal reliability warnings, and a 5-class probability bar chart + table.

#### 3.6.3 1D Grad-CAM Visualization
Computes live `GradCAM1D` heatmaps on the active checkpoint, displaying Peak Saliency Timestamp (s), High-Salience Coverage (`> 0.45`), Perturbation Stability ($r$), and an interactive toggle between the **1D Grad-CAM Saliency Overlay (All 12 Leads)** and the **Clean 12-Lead ECG Explorer**.

#### 3.6.4 RAG-Based Supporting Information
Displays grounded clinical guideline sections (1–7) and an interactive chatbot tab citing AHA/ACCF/HRS and ESC criteria with traceable DOIs, quick question chips, and out-of-domain refusal.

---

### 3.7 Experimental Evaluation and Results

#### Classification Performance & Model Comparison (`N = 1,125` Held-Out Test Set)

| Model / Checkpoint | Source File | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| **Legacy Benchmark Checkpoint** | `models/ecg_federated_weighted_best.pth` (`results/metrics.json`) | **96.62%** | **96.85%** | **96.70%** | **96.60%** |
| **Centralized `ECG_CNN_V3`** | `results/centralized/ECG_CNN_V3_best.pth` | **100.00%** | **1.0000** | **1.0000** | **1.0000** |
| **Centralized `ResNet1D`** | `results/model_comparison/ResNet1D/` | **100.00%** | — | — | **1.0000** |
| **Centralized `InceptionTime1D`** | `results/model_comparison/InceptionTime1D/` | **100.00%** | — | — | **1.0000** |

#### FedAvg vs. Fed-CWA Federated Suite (`results/federated_suite/federated_benchmark_summary.json`)

| Configuration | Strategy | Partition | Test Accuracy | Test Macro-F1 | Best Round | Training Time |
|---|---|---|---:|---:|---:|---:|
| Standard FedAvg (IID) | `FED_AVG` | `IID` | 100.0% | 100.0% | Round 7 | 129.8 s |
| Standard FedAvg (Non-IID Dir-0.5) | `FED_AVG` | `NON_IID` | 100.0% | 100.0% | Round 6 | 153.6 s |
| **Proposed Fed-CWA (Non-IID Dir-0.5)** | **`FED_CWA`** | **`NON_IID`** | **100.0%** | **100.0%** | **Round 5** | **142.2 s** |

*(Note: Because the 7,500-record synthetic dataset has clean parameterized wave separation, all federated configurations converge to 100.0% final test accuracy; `Fed-CWA`'s measurable advantage on this benchmark is reaching optimal validation convergence faster at **Round 5** vs. Rounds 6–7 for `FedAvg`.)*

#### Exact Confusion Matrix (`results/metrics.json`, Legacy 96.62% Checkpoint, N = 1,125)

```
                     PREDICTED CLASS
             CD     HYP     MI    NORM   STTC    Total
Actual CD    218      0      0       9      0      227
Actual HYP     0    218      0      10      0      228
Actual MI      0      0    219      13      0      232
Actual NORM    0      0      0     203      0      203
Actual STTC    0      0      0       6    229      235
Total        218    218    219     241    229     1125
```

#### Per-Class Performance Analysis (`results/metrics.json`, 96.62% Checkpoint)
* **CD (Conduction Disturbance):** Precision: 100.00%, Recall: 96.04%, F1-Score: 97.98% (Support: 227)
* **HYP (Hypertrophy):** Precision: 100.00%, Recall: 95.61%, F1-Score: 97.76% (Support: 228)
* **MI (Myocardial Infarction):** Precision: 100.00%, Recall: 94.40%, F1-Score: 97.12% (Support: 232)
* **NORM (Normal Sinus Rhythm):** Precision: 84.23%, Recall: 100.00%, F1-Score: 91.44% (Support: 203)
* **STTC (ST/T Changes):** Precision: 100.00%, Recall: 97.45%, F1-Score: 98.71% (Support: 235)

#### 1D Grad-CAM Perturbation Stability (`results/explainability/xai_study_results.json`)

| Test Sample | True / Predicted | Model Confidence | Peak Time | Salience Coverage | Stability Correlation ($r$) | Visualization Artifact |
|---|---|---:|---:|---:|---:|---|
| Sample #4 | `CD` / `CD` | 98.84% | 1.93 s | 13.5% | **0.9998** | `gradcam_class_CD_sample_4.png` |
| Sample #0 | `HYP` / `HYP` | 97.03% | 8.18 s | 24.8% | **0.9963** | `gradcam_class_HYP_sample_0.png` |
| Sample #7 | `MI` / `MI` | 97.68% | 1.66 s | 45.6% | **0.9992** | `gradcam_class_MI_sample_7.png` |
| Sample #20 | `NORM` / `NORM` | 97.82% | 2.45 s | 33.3% | **0.9984** | `gradcam_class_NORM_sample_20.png` |
| Sample #1 | `STTC` / `STTC` | 99.40% | 9.33 s | 16.5% | **0.9997** | `gradcam_class_STTC_sample_1.png` |

#### RAG Output Evaluation (`results/rag_evaluation/rag_evaluation_metrics.json`)
Evaluated on 12 queries (8 in-domain cardiology questions, 4 out-of-domain distractors):
* **Mean Reciprocal Rank (MRR):** **1.0000**
* **Mean Precision@3 (In-Domain):** **79.17%**
* **Out-of-Domain Refusal Accuracy:** **100.00%**
* **Relevance Threshold:** **0.10**

---

## CHAPTER 4 – CONCLUSION

### 4.1 Conclusion
CardioAI integrates privacy-aware federated training (`Fed-CWA`), 1D Grad-CAM temporal explainability (`GradCAM1D`), and source-grounded clinical retrieval (`src/rag/`) into a unified Streamlit decision-support prototype (`app.py`). All 34 automated `pytest` checks and 27 `unittest` checks pass, confirming reproducibility across preprocessing, model architectures, federated aggregation, Grad-CAM stability, and RAG out-of-domain refusal.

---

### 4.2 Future Scope
1. **Real Clinical PTB-XL Training:** Extract the complete 21,799-record PhysioNet PTB-XL waveform archive and run `src/ptbxl_loader.py` + `src/federated/train_fl.py` to benchmark `Fed-CWA` vs. `FedAvg` on authentic clinical ECG noise and multi-pathology variance.
2. **Multi-Label Co-Morbidity Support:** Replace mutually exclusive 5-class `CrossEntropyLoss` with `BCEWithLogitsLoss` so concurrent conditions (e.g., `MI + CD`) can be detected simultaneously.
3. **Differential Privacy & Asynchronous FL:** Add gradient clipping and $(\epsilon, \delta)$-differential privacy noise alongside asynchronous client updates.
4. **Dense Biomedical RAG Embeddings:** Upgrade TF-IDF lexical scoring to BioBERT/PubMedBERT dense retrieval with expanded cardiology guideline corpora.

---

## REFERENCES

1. P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F. I. Lunze, W. Samek, and T. Schaeffter, "PTB-XL, a large publicly available electrocardiography dataset," *Nature Scientific Data*, vol. 7, no. 1, p. 154, 2020. DOI: `10.1038/s41597-020-0386-4`.
2. A. Y. Hannun, P. Rajpurkar, M. Haghpanahi, et al., "Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network," *Nature Medicine*, vol. 25, no. 1, pp. 65–69, 2019. DOI: `10.1038/s41591-018-0268-3`.
3. A. H. Ribeiro, M. H. Ribeiro, G. M. Paixao, et al., "Automatic diagnosis of the 12-lead ECG using a deep neural network," *Nature Communications*, vol. 11, no. 1, p. 1760, 2020. DOI: `10.1038/s41467-020-15432-4`.
4. N. Strodthoff, P. Wagner, T. Schaeffter, and W. Samek, "Deep learning for ECG analysis: Benchmarks and knowledge mapping on PTB-XL," *IEEE Journal of Biomedical and Health Informatics*, vol. 25, no. 5, pp. 1519–1528, 2021. DOI: `10.1109/JBHI.2020.3022989`.
5. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-efficient learning of deep networks from decentralized data," in *Proc. AISTATS*, pp. 1273–1282, 2017.
6. T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated optimization in heterogeneous networks," in *Proc. MLSys*, vol. 2, pp. 429–450, 2020.
7. S. P. Karimireddy, S. Kale, M. Mohri, S. Reddi, S. Stich, and A. T. Suresh, "SCAFFOLD: Stochastic controlled averaging for federated learning," in *Proc. ICML*, pp. 5132–5143, 2020.
8. P. Kairouz, H. B. McMahan, B. Avent, et al., "Advances and open problems in federated learning," *Foundations and Trends in Machine Learning*, vol. 14, no. 1–2, pp. 1–210, 2021.
9. N. Rieke, J. Hancox, W. Li, et al., "The future of digital health with federated learning," *NPJ Digital Medicine*, vol. 3, no. 1, p. 119, 2020. DOI: `10.1038/s41746-020-00323-1`.
10. R. R. Selvaraju, M. Cogswell, A. Das, et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, pp. 618–626, 2017. DOI: `10.1109/ICCV.2017.74`.
11. J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, "Sanity checks for saliency maps," in *Proc. NeurIPS*, vol. 31, 2018.
12. P. Lewis, E. Perez, A. Piktus, et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. NeurIPS*, vol. 33, pp. 9459–9474, 2020.
13. K. Singhal, S. Azizi, T. Tu, et al., "Large language models encode clinical knowledge," *Nature*, vol. 620, no. 7972, pp. 172–180, 2023. DOI: `10.1038/s41586-023-06291-2`.
14. P. M. Rautaharju, B. Surawicz, L. S. Gettes, et al., "AHA/ACCF/HRS recommendations for the standardization and interpretation of the electrocardiogram: part IV: ST-segment, T and U waves, and the QT interval," *Journal of the American College of Cardiology*, vol. 53, no. 11, pp. 982–991, 2009. DOI: `10.1016/j.jacc.2008.12.014`.
15. B. Ibanez, S. James, S. Agewall, et al., "2017 ESC Guidelines for the management of acute myocardial infarction in patients presenting with ST-segment elevation," *European Heart Journal*, vol. 39, no. 2, pp. 119–177, 2018. DOI: `10.1093/eurheartj/ehx393`.
16. R. A. Byrne, X. Rossello, J. J. Coughlan, et al., "2023 ESC Guidelines for the management of acute coronary syndromes," *European Heart Journal*, vol. 44, no. 38, pp. 3720–3826, 2023. DOI: `10.1093/eurheartj/ehad191`.

---

## APPENDICES

### Appendix A: Dataset Sample
* **Array Shape:** `(1000, 12)` (`float32`), 100 Hz over 10 seconds
* **Lead Order:** `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`

### Appendix B: Output Artifacts in `results/`
* `results/confusion_matrix.png`, `results/centralized/ECG_CNN_V3_confusion_matrix.png`, `results/centralized/ECG_CNN_V3_roc_curve.png`, `results/centralized/ECG_CNN_V3_learning_curves.png`
* `results/explainability/gradcam_class_{CD,HYP,MI,NORM,STTC}_sample_*.png`
* `results/federated_suite/fed_cwa_non_iid/round_history.png`
* `results/model_comparison/architecture_comparison_chart.png`

### Appendix C: Important Code Snippets

#### 1. 1D Grad-CAM (`src/explainability/grad_cam.py`)
```python
def generate_heatmap(self, input_tensor, target_class=None):
    self.model.zero_grad()
    input_tensor = input_tensor.clone().detach().requires_grad_(True)
    outputs = self.model(input_tensor)
    probs = torch.softmax(outputs, dim=1)
    if target_class is None:
        target_class = int(torch.argmax(outputs, dim=1).item())
    score = outputs[0, target_class]
    score.backward()
    weights = torch.mean(self.gradients[0], dim=-1, keepdim=True)
    cam = F.relu(torch.sum(weights * self.activations[0], dim=0))
    cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=input_tensor.size(-1), mode="linear", align_corners=False)
    cam = cam.squeeze().cpu().detach().numpy()
    heatmap = (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() - cam.min() > 1e-8 else np.zeros_like(cam)
    return heatmap, target_class, float(probs[0, target_class].item())
```

#### 2. Proposed Fed-CWA Entropy Weighting (`src/federated/imbalance_fl.py`)
```python
def compute_client_entropy_weights(client_sample_counts, client_class_distributions, num_classes=5, lambda_div=0.5):
    adjusted_counts = []
    max_entropy = np.log(num_classes) if num_classes > 1 else 1.0
    for k in range(len(client_sample_counts)):
        n_k = client_sample_counts[k]
        dist = np.array(client_class_distributions[k], dtype=np.float32)
        if n_k > 0 and dist.sum() > 0:
            probs = dist / dist.sum()
            non_zero_probs = probs[probs > 0]
            norm_entropy = float(-np.sum(non_zero_probs * np.log(non_zero_probs)) / max_entropy)
        else:
            norm_entropy = 0.0
        adjusted_counts.append(n_k * (1.0 + lambda_div * norm_entropy))
    total_adjusted = sum(adjusted_counts)
    return [float(c / total_adjusted) for c in adjusted_counts]
```

### Appendix D: Experimental Configuration
* **Random Seed:** 42
* **Optimizer:** AdamW (`lr=1e-3`) with Cosine Annealing scheduler
* **Federated Rounds / Local Epochs:** 10 rounds (`best_round=5` for Fed-CWA), 3 local epochs/round
* **Dirichlet Non-IID Parameter ($\alpha$):** 0.5
* **RAG Relevance Threshold ($\tau$):** 0.10
