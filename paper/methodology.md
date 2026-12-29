# Proposed Methodology

We formulate an integrated, end-to-end framework for privacy-preserving 12-lead electrocardiogram (ECG) classification, multi-channel temporal attribution, and evidence-grounded decision support. The architecture comprises four interconnected subsystems:
1. Deep feature extraction across comparative temporal architectures,
2. An imbalance-aware federated learning protocol (**Fed-CWA**),
3. A 1D Grad-CAM temporal explainability engine with perturbation stability verification, and
4. A source-grounded Retrieval-Augmented Generation (RAG) assistant with traceable medical literature citations and uncertainty refusal.

```
+--------------------------------------------------------------------------------------------------+
|                                    PROPOSED SYSTEM ARCHITECTURE                                  |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   +--------------------------+          +--------------------------+                             |
|   |   HOSPITAL CLIENT 1      |          |   HOSPITAL CLIENT K      |   (Non-IID Dirichlet Skew)  |
|   |  - Private 12-Lead ECGs  |          |  - Private 12-Lead ECGs  |   Alpha = 0.5               |
|   |  - Local Preprocessing   |          |  - Local Preprocessing   |                             |
|   |  - Inverse-Freq Loss     |          |  - Inverse-Freq Loss     |                             |
|   +------------+-------------+          +------------+-------------+                             |
|                | Local Parameter Updates             | Local Parameter Updates                   |
|                v (\theta_t^1)                        v (\theta_t^K)                              |
|   +----------------------------------------------------------------+                             |
|   |                  CENTRAL FEDERATED AGGREGATOR                  |                             |
|   |   - Diagnostic Diversity Evaluation (Shannon Entropy H_k)      |                             |
|   |   - Proposed Fed-CWA Aggregation: \theta_{t+1} = \sum \omega_k \theta_t^k                   |
|   +--------------------------------+-------------------------------+                             |
|                                    | Global Model Weights \theta_{t+1}                           |
|                                    v                                                             |
|   +----------------------------------------------------------------+                             |
|   |                  DEPLOYED DIAGNOSTIC ENGINE                    |                             |
|   |   - Input: 12-Lead Signal X \in R^{12 x 1000} (100 Hz, 10s)    |                             |
|   |   - Model: ECG_CNN_V3 / ResNet1D / InceptionTime1D             |                             |
|   |   - Output: Class Posterior Probabilities P(y|X)               |                             |
|   +----------------+-------------------------------+---------------+                             |
|                    |                               |                                             |
|                    v                               v                                             |
|   +--------------------------------+   +--------------------------------+                        |
|   |      1D GRAD-CAM EXPLAINER     |   |      SOURCE-GROUNDED RAG       |                        |
|   |  - Gradient backpropagation    |   |  - AHA/ACC & ESC Guidelines    |                        |
|   |  - Lead-resolved temporal maps |   |  - N-gram TF-IDF & Cosine Sim  |                        |
|   |  - Stability check r > 0.99    |   |  - Calibrated Refusal (Tau)    |                        |
|   +--------------------------------+   +--------------------------------+                        |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
```

---

## 1. Problem Formulation and Signal Representation

Let an individual 12-lead electrocardiogram record be represented as a spatio-temporal matrix:
$$\mathbf{X} \in \mathbb{R}^{L \times C}$$
where $L = 1,000$ discrete temporal samples (corresponding to a 10-second duration sampled at frequency $f_s = 100\text{ Hz}$), and $C = 12$ denotes the standard clinical lead configuration:
$$\text{Leads} = \{ \text{I}, \text{II}, \text{III}, \text{aVR}, \text{aVL}, \text{aVF}, \text{V}_1, \text{V}_2, \text{V}_3, \text{V}_4, \text{V}_5, \text{V}_6 \}$$
Prior to neural ingestion, signals are transposed to channel-first representation $\mathbf{X} \in \mathbb{R}^{C \times L}$ and subjected to instance-level lead-wise z-score standardization:
$$\bar{\mathbf{X}}_{c, t} = \frac{\mathbf{X}_{c, t} - \mu_c}{\sigma_c + \epsilon}, \quad \mu_c = \frac{1}{L} \sum_{t=1}^L \mathbf{X}_{c, t}, \quad \sigma_c = \sqrt{\frac{1}{L} \sum_{t=1}^L (\mathbf{X}_{c, t} - \mu_c)^2}$$
where $\epsilon = 10^{-8}$ prevents division by zero. Flatline signals satisfying $\sigma_c < 10^{-4}$ across all leads are rejected as telemetry dropouts.

Each recording is assigned a diagnostic ground-truth label $y \in \mathcal{Y} = \{0, 1, 2, 3, 4\}$, corresponding to the five primary diagnostic superclasses:
- $y=0$: Conduction Disturbance (**CD**)
- $y=1$: Hypertrophy (**HYP**)
- $y=2$: Myocardial Infarction (**MI**)
- $y=3$: Normal ECG (**NORM**)
- $y=4$: ST/T Change (**STTC**)

---

## 2. Neural Feature Extraction Architectures

To establish rigorous comparative benchmarks, we implement and evaluate three distinct neural network topologies:

### 2.1 Baseline 1D Convolutional Neural Network (`ECG_CNN_V3`)
Designed for edge-deployable telemetry hardware, `ECG_CNN_V3` prioritizes high representational capacity with minimal parameter footprint (38,821 parameters):
- **Stage 1:** $\text{Conv1D}(12 \to 32, \text{kernel}=7, \text{stride}=1, \text{padding}=3) \to \text{BatchNorm1D}(32) \to \text{ReLU} \to \text{MaxPool1D}(2) \to \text{Dropout}(0.30)$
- **Stage 2:** $\text{Conv1D}(32 \to 64, \text{kernel}=5, \text{stride}=1, \text{padding}=2) \to \text{BatchNorm1D}(64) \to \text{ReLU} \to \text{MaxPool1D}(2) \to \text{Dropout}(0.30)$
- **Stage 3:** $\text{Conv1D}(64 \to 128, \text{kernel}=5, \text{stride}=1, \text{padding}=2) \to \text{BatchNorm1D}(128) \to \text{ReLU} \to \text{AdaptiveAvgPool1D}(1) \to \text{Dropout}(0.35)$
- **Classifier:** $\text{Linear}(128 \to 5)$ producing unnormalized class logits $\mathbf{z} \in \mathbb{R}^5$.

### 2.2 1D Deep Residual Network (`ResNet1D`)
`ResNet1D` comprises 343,109 parameters structured across three residual blocks with projection skip connections:
$$\mathbf{y}_l = \mathcal{F}(\mathbf{x}_l, \{W_l\}) + \mathcal{W}_s \mathbf{x}_l$$
where $\mathcal{F}$ represents a two-layer stacked $\text{Conv1D}$ block with kernel size 5, and $\mathcal{W}_s$ denotes a $1 \times 1$ convolution matching channel dimensions upon spatial downsampling.

### 2.3 Multi-Scale Temporal Inception Network (`InceptionTime1D`)
`InceptionTime1D` comprises 56,645 parameters. Each Inception block applies a bottleneck $1 \times 1$ convolution to reduce channel dimensionality, followed by parallel convolutions with multiple temporal receptive fields:
$$\text{Output} = \left[ \text{Conv1D}_{k=3}(\mathbf{x}) \parallel \text{Conv1D}_{k=5}(\mathbf{x}) \parallel \text{Conv1D}_{k=11}(\mathbf{x}) \parallel \text{MaxPool1D}_{k=3}(\mathbf{x}) \right]$$
This multi-kernel structure simultaneously captures sharp ventricular spikes and gradual ST-T repolarization waves.

---

## 3. Imbalance-Aware Federated Learning Protocol (Fed-CWA)

### 3.1 Non-IID Dirichlet Client Simulation
We simulate $K = 5$ decentralized hospital clients. To simulate real-world inter-institutional patient heterogeneity, training records are partitioned according to a symmetric Dirichlet distribution:
$$\mathbf{p}_c \sim \text{Dir}(\alpha), \quad \alpha = 0.5$$
where $\mathbf{p}_c \in \mathbb{R}^K$ governs the allocation proportion of class $c$ across the $K$ hospital nodes. A low concentration parameter $\alpha = 0.5$ induces severe pathological skew, resulting in hospital partitions where specific pathologies are under-represented or absent.

### 3.2 Local Imbalance-Aware Loss Objective
To mitigate local gradient drift towards locally dominant classes, client $k$ optimizes a smoothed class-frequency weighted cross-entropy loss with label smoothing:
$$\mathcal{L}_k(\theta) = - \frac{1}{n_k} \sum_{i=1}^{n_k} w_{y_i}^k \sum_{c=0}^{C-1} q_{i, c} \log \hat{p}_{i, c}$$
where $q_{i, c} = (1 - \epsilon_{\text{smooth}}) \mathbb{I}(y_i = c) + \frac{\epsilon_{\text{smooth}}}{C}$ with $\epsilon_{\text{smooth}} = 0.04$, and local class weights are dynamically computed via:
$$w_c^k = \left( \frac{n_k}{C \cdot \max(n_{k, c}, 1)} \right)^\gamma, \quad \gamma = 0.5$$
The exponent $\gamma$ smooths extreme weights, preventing gradient instability in severely depleted classes.

### 3.3 Diagnostic Diversity Server Aggregation (Fed-CWA)
Standard FedAvg weights client models purely by sample volume: $\omega_k^{\text{FedAvg}} = \frac{n_k}{N}$. Under non-IID conditions, this rewards high-volume outpatient clinics with homogeneous distributions. 

Our proposed **Class-Weighted Aggregation (Fed-CWA)** calculates the empirical Shannon entropy of the diagnostic label distribution at each client node:
$$H_k = - \sum_{c=0}^{C-1} \hat{p}_{k, c} \log_2 (\hat{p}_{k, c} + \varepsilon), \quad \hat{p}_{k, c} = \frac{n_{k, c}}{n_k}$$
where $\varepsilon = 10^{-12}$. The maximum possible entropy for $C=5$ equiprobable classes is $H_{\max} = \log_2(5) \approx 2.3219\text{ bits}$. 

A diagnostic diversity score $\beta_k$ is computed as:
$$\beta_k = \frac{n_k}{N} \cdot \left( \frac{H_k}{H_{\max}} \right)^\eta, \quad \eta = 1.0$$
The global server aggregation weights $\omega_k$ are normalized:
$$\omega_k = \frac{\beta_k}{\sum_{j=1}^K \beta_j}$$
The global model update at round $t+1$ is aggregated as:
$$\theta_{t+1} = \sum_{k=1}^K \omega_k \theta_{t+1}^k$$
Clients maintaining balanced diagnostic profiles receive boosted aggregation authority, preventing specialized clinics from being drowned out by volume-heavy homogeneous clinics.

---

## 4. 1D Grad-CAM Temporal Explainability

To visualize which temporal regions drive class predictions, we adapt Gradient-weighted Class Activation Mapping (Grad-CAM) to multi-channel 1D temporal convolutions.

Let $A^m \in \mathbb{R}^{L'}$ denote the activation map of the $m$-th feature channel in the final convolutional layer, and let $y^c$ represent the model output score for target class $c$. The importance weight $\alpha_m^c$ is computed via global average pooling of gradients:
$$\alpha_m^c = \frac{1}{L'} \sum_{t=1}^{L'} \frac{\partial y^c}{\partial A^m(t)}$$
The class-specific 1D temporal heat attribution map is obtained by a weighted linear combination followed by a rectified linear unit (ReLU):
$$M^c(t) = \text{ReLU}\left( \sum_{m=1}^M \alpha_m^c A^m(t) \right)$$
$M^c(t)$ is linearly interpolated to the original signal length $L = 1,000$ and normalized to the range $[0, 1]$:
$$\tilde{M}^c(t) = \frac{M^c(t) - \min M^c}{\max M^c - \min M^c + \epsilon}$$

### 4.1 Perturbation Stability Assessment
To verify that saliency maps are not artifacts of high-frequency noise, we perform a quantitative stability check under controlled Gaussian perturbations:
$$\tilde{\mathbf{X}} = \mathbf{X} + \boldsymbol{\delta}, \quad \boldsymbol{\delta} \sim \mathcal{N}(0, \sigma_{\text{noise}}^2 \mathbf{I})$$
where $\sigma_{\text{noise}} = 0.015$. The attribution stability coefficient is measured by Pearson correlation:
$$r_{\text{stability}} = \frac{\sum_{t} (\tilde{M}(t) - \bar{M})(\tilde{M}'(t) - \bar{M}')}{\sqrt{\sum_t (\tilde{M}(t) - \bar{M})^2 \sum_t (\tilde{M}'(t) - \bar{M}')^2}}$$
A stable attribution pipeline must satisfy $r_{\text{stability}} > 0.90$.

---

## 5. Source-Grounded Medical RAG Pipeline

The RAG subsystem retrieves authentic clinical guidance from primary cardiology consensus guidelines (AHA/ACCF/HRS and ESC) without hallucination.

### 5.1 Corpus Ingestion and Section-Aware Semantic Chunking
Clinical texts are parsed into semantic chunks that preserve markdown header hierarchies (`## Section`) and attach standardized citation tags:
$$\text{Tag}_j = [\text{Issuing Body}, \text{Year} \mid \text{DOI}]$$
This ensures diagnostic voltage thresholds (e.g., "$J\text{-point elevation} \ge 0.20\text{ mV in men } \ge 40$") remain intact within single semantic contexts.

### 5.2 Retrieval and Uncertainty Refusal Filter
Queries and passage chunks are vectorized via sublinear n-gram TF-IDF ($n \in [1, 3]$) and ranked by cosine similarity:
$$\text{Sim}(q, c_j) = \frac{\mathbf{q} \cdot \mathbf{v}_j}{\|\mathbf{q}\|_2 \|\mathbf{v}_j\|_2}$$
To eliminate clinical hallucination on non-cardiac or adversarial queries, a calibrated threshold $\tau = 0.10$ governs response generation:
$$\text{Response}(q) = \begin{cases} 
\text{Grounded Explanation with Citations}, & \text{if } \max_j \text{Sim}(q, c_j) \ge \tau \\
\text{REFUSAL\_INSUFFICIENT\_EVIDENCE Notice}, & \text{if } \max_j \text{Sim}(q, c_j) < \tau
\end{cases}$$
When refused, the system returns an educational refusal notice and disclaims speculative recommendations.

