# Research Paper Outline

**Title:** Privacy-Preserving 12-Lead Electrocardiogram Classification via Imbalance-Aware Federated Learning, 1D Grad-CAM Explainability, and Source-Grounded Medical RAG

**Target Venues:**
- IEEE Journal of Biomedical and Health Informatics (J-BHI)
- Computers in Biology and Medicine (Elsevier)
- Artificial Intelligence in Medicine (Elsevier)
- IEEE International Conference on Bioinformatics and Biomedicine (BIBM)

---

## 1. Introduction
- Global epidemiological burden of cardiovascular disease (CVD) and diagnostic value of 12-lead ECG.
- The tension between multi-institutional data aggregation needs and patient health information privacy regulations (HIPAA, GDPR).
- Limitations of standard Federated Averaging (FedAvg) in the presence of severe cross-institutional diagnostic label heterogeneity (Non-IID skew).
- The black-box dilemma in clinical deep learning and the requirement for interpretable temporal attributions (Grad-CAM).
- The need for grounded, non-hallucinating clinical decision support using Retrieval-Augmented Generation (RAG) with traceable medical literature citations.
- Summary of core contributions.

## 2. Related Work
- Deep learning architectures for multi-lead ECG classification (1D CNNs, ResNet1D, InceptionTime, Transformers).
- Federated Learning in digital healthcare: Foundations, FedAvg, FedProx, and Non-IID challenges.
- Handling label skew and class imbalance in federated settings.
- Explainable AI (XAI) for biomedical time-series (Grad-CAM, Integrated Gradients).
- Retrieval-Augmented Generation (RAG) in specialized clinical domains.

## 3. Materials and Problem Formulation
- 12-lead ECG signal representation: 1,000 temporal samples across 12 standard leads at 100 Hz.
- Target diagnostic superclasses: Conduction Disturbance (CD), Hypertrophy (HYP), Myocardial Infarction (MI), Normal ECG (NORM), and ST/T Changes (STTC).
- Distinction between synthetic physiological benchmark generation and authentic clinical datasets (PTB-XL, Chapman-Shaoxing).
- Patient-level split methodology to guarantee zero patient leakage.

## 4. Proposed Methodology
- **Deep Feature Extraction:** Lightweight 1D Convolutional Neural Network baseline (`ECG_CNN_V3`), 1D Deep Residual Network (`ResNet1D`), and Multi-Scale Temporal Inception Network (`InceptionTime1D`).
- **Federated Learning Framework:**
  - Standard Sample-Weighted FedAvg under IID client partitioning.
  - Non-IID Dirichlet distribution ($\text{Dir}(\alpha)$) client simulation.
- **Proposed Defensible Contribution: Fed-CWA (Class-Weighted Aggregation & Frequency-Aware Objective):**
  - Smooth inverse class-frequency local loss to mitigate local dominant-class drift.
  - Diagnostic Diversity-Adjusted Aggregation (Shannon entropy weighting) ensuring minority pathology representations are preserved during server averaging.
- **Explainable AI (1D Grad-CAM):**
  - Formulation for multi-channel temporal convolutions.
  - Attribution stability assessment under controlled Gaussian input perturbations.
- **Source-Grounded Medical RAG Pipeline:**
  - Clinical knowledge base indexing (AHA/ACC/HRS, ESC guidelines).
  - Semantic section chunking and traceable citation metadata.
  - Relevance score calibration and out-of-domain uncertainty refusal mechanism.

## 5. Experimental Setup and Evaluation Protocol
- Environmental specifications and reproducibility settings.
- Evaluation metrics: Accuracy, Macro Precision, Macro Recall, Macro F1-score, Weighted F1-score, Per-Class Sensitivity, One-vs-Rest ROC-AUC, and PR-AUC.
- RAG evaluation: In-domain Precision@3, MRR, and Out-of-Domain Refusal Accuracy.

## 6. Experimental Results and Discussion
- Centralized baseline benchmark across architectures (`ECG_CNN_V3`, `ResNet1D`, `InceptionTime1D`, Augmented).
- Comparative Federated Learning results: Centralized vs. FedAvg (IID) vs. FedAvg (Non-IID) vs. Proposed Fed-CWA (Non-IID).
- Per-class breakdown and minority class recall under label skew.
- Explainability case studies across the 5 cardiac conditions.
- Retrieval accuracy and grounding fidelity of the RAG assistant.

## 7. Limitations and Ethical Considerations
- Discrepancy between synthetic mathematical waveform calibration and real-world multi-label clinical noise.
- Simulated client environments vs. real distributed hospital infrastructure.
- Privacy considerations: gradient leakage risks and differential privacy requirements.
- Medical safety disclaimer and regulatory compliance.

## 8. Conclusion and Future Work
