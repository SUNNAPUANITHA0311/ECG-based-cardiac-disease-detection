# Related Work

The integration of deep learning, decentralized federated learning, explainable artificial intelligence (XAI), and retrieval-augmented generation (RAG) for electrocardiogram (ECG) diagnostics sits at the intersection of several rapidly advancing research domains.

---

## 1. Deep Learning for Multi-Lead ECG Diagnostics

Automated analysis of 12-lead electrocardiograms has evolved from classical feature engineering (e.g., Pan-Tompkins QRS detection and discrete wavelet transforms) to end-to-end deep neural representations. Hannun et al. (2019) demonstrated cardiologist-level arrhythmia detection using a 34-layer residual convolutional neural network on single-lead ambulatory recordings. For standard 12-lead recordings, Ribeiro et al. (2020) trained a deep 1D ResNet on over 2 million clinical ECGs, matching physician diagnostic performance across six common abnormalities. 

Contemporary architectures for multi-channel temporal signals largely fall into three categories:
1. **Lightweight 1D Convolutional Neural Networks:** Multi-stage Conv1D architectures with Batch Normalization and aggressive pooling that minimize computational complexity for edge deployment (Kiranyaz et al., 2016).
2. **Deep Residual Networks (ResNet1D):** Skip-connection topologies that prevent vanishing gradients across deep receptive fields, enabling long-range temporal feature extraction (He et al., 2016; Strodthoff et al., 2021).
3. **Multi-Scale Inception Models (InceptionTime):** Parallel convolutional filters of varying temporal kernel lengths that simultaneously capture local high-frequency spikes (e.g., QRS notches, pacemaker spikes) and broad low-frequency morphologies (e.g., T-wave inversions, ST-segment deviations) without explosive parameter growth (Fawaz et al., 2020).

Despite their empirical success, these models have predominantly been developed in centralized paradigms where raw patient data are pooled into unified cloud repositories—an assumption increasingly incompatible with modern privacy regulations.

---

## 2. Federated Learning in Digital Health & Cross-Silo Medicine

Federated Learning (FL), introduced by McMahan et al. (2017) via the Federated Averaging (**FedAvg**) algorithm, decouples model training from direct data access by transmitting only model parameter updates between client nodes and a central server. In healthcare, "cross-silo" federated architectures enable consortia of hospitals to collaboratively train clinical models while adhering to HIPAA and GDPR privacy mandates (Rieke et al., 2020; Sheller et al., 2020).

In the cardiovascular domain, initial investigations have confirmed the viability of federated ECG interpretation. Raza et al. (2021) demonstrated that distributed CNN training achieved diagnostic parity with centralized benchmarks across balanced hospital partitions. However, these foundational studies predominantly relied on the assumption of **Independent and Identically Distributed (IID)** data across clients.

---

## 3. The Non-IID Label Skew Challenge in Healthcare

When applied across diverse healthcare institutions, standard FedAvg degrades significantly in convergence speed and generalization due to **Non-IID label distribution skew** (Kairouz et al., 2021; Li et al., 2020). Regional specialized clinics encounter pathology distributions fundamentally determined by their patient demographics, clinical specialties, and referral patterns (e.g., specialized cardiac catheterization facilities observe a disproportionate volume of acute myocardial infarction, while outpatient screening clinics observe predominantly normal sinus rhythms).

Under severe label heterogeneity, client-side loss functions optimize towards discordant local empirical optima, inducing **client drift** (Karimireddy et al., 2020). The standard sample-weighted aggregation rule:
$$w_{t+1} = \sum_{k=1}^K \frac{n_k}{N} w_{t+1}^k$$
over-indexes on high-volume outpatient clinics possessing predominantly healthy records, causing the global model to suppress feature gradients corresponding to acute minority pathologies such as acute MI or ventricular conduction blocks.

Existing countermeasures largely incorporate proximal regularization terms to constrain local weights to the global model (FedProx; Li et al., 2020) or utilize control variates to correct local gradient directions (SCAFFOLD; Karimireddy et al., 2020). However, these algorithms do not explicitly account for local diagnostic diversity or the critical clinical imperative that diagnostic recall on high-mortality minority pathologies must not be sacrificed for aggregate accuracy. This gap motivates our proposed **Fed-CWA** strategy.

---

## 4. Explainable AI (XAI) for Electrophysiological Time-Series

Deep neural networks deployed in clinical cardiology are inherently high-risk black-box systems. Regulatory frameworks (e.g., the European Union Artificial Intelligence Act) and clinical governance guidelines require that algorithm outputs provide interpretable justification for clinical review (Rudin, 2019).

In computer vision, Gradient-weighted Class Activation Mapping (**Grad-CAM**; Selvaraju et al., 2017) provides visual explanations by computing the gradient of the target class score with respect to feature activation maps in the final convolutional layer. While Grad-CAM has been extensively adapted for 2D medical imaging (e.g., chest radiographs and brain MRI), its direct adaptation to multi-channel 1D electrophysiological signals poses unique temporal alignment challenges. Attribution maps must precisely resolve cardiac phases—distinguishing P-wave atrial depolarization (0–120 ms), QRS ventricular depolarization (120–220 ms), and ST-T repolarization (220–450 ms)—across 12 simultaneous spatial perspectives. Furthermore, XAI methods must satisfy quantitative sanity checks (Adebayo et al., 2018) and demonstrate attribution stability against physiological noise.

---

## 5. Retrieval-Augmented Generation (RAG) for Clinical Decision Support

Recent advances in Large Language Models (LLMs) have spurred interest in automated medical question-answering and report generation. However, ungrounded LLMs exhibit well-documented propensities for **hallucination**—generating factually erroneous diagnostic thresholds or fabricated pharmacological directives that present severe clinical liability (Singhal et al., 2023; Thirunavukarasu et al., 2023).

Retrieval-Augmented Generation (**RAG**; Lewis et al., 2020) mitigates hallucination by dynamically retrieving validated text passages from an external knowledge base prior to response generation. In clinical cardiology, clinical consensus guidelines published by the American Heart Association (AHA), the American College of Cardiology Foundation (ACCF), the Heart Rhythm Society (HRS), and the European Society of Cardiology (ESC) provide the gold-standard criteria for electrocardiographic interpretation. Despite this, existing clinical RAG architectures frequently lack:
1. Strict adherence to traceable Digital Object Identifiers (DOIs) and publication sections,
2. Section-aware semantic chunking that avoids splitting diagnostic voltage thresholds across arbitrary token windows, and
3. Calibrated uncertainty refusal filters that actively decline to answer non-cardiac or low-confidence queries to protect patient safety.

Our work synthesizes these distinct threads into a unified, privacy-preserving, explainable, and source-grounded diagnostic framework.

