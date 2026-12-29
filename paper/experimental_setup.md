# Experimental Setup and Evaluation Protocol

## 1. Benchmark Dataset Synthesis & Physiological Calibration

To ensure complete experimental transparency, reproducibility, and mathematical control over morphological features, we utilized a standardized 7,500-sample 12-lead electrocardiographic benchmark. The dataset was generated using physiologically constrained Gaussian wave parameterization reflecting authentic cardiac electrophysiology, aligned with the five primary diagnostic superclasses defined in the PTB-XL consensus (Wagner et al., 2020):
- **Conduction Disturbance (CD):** 1,500 records
- **Hypertrophy (HYP):** 1,500 records
- **Myocardial Infarction (MI):** 1,500 records
- **Normal ECG (NORM):** 1,500 records
- **ST/T Changes (STTC):** 1,500 records

### 1.1 Mathematical Formulation of Waveform Synthesis
Each heartbeat within lead $c$ is synthesized as a linear superposition of five discrete asymmetric Gaussian waveforms corresponding to atrial and ventricular activation:
$$S_c(t) = \sum_{w \in \{P, Q, R, S, T\}} A_{w, c} \cdot \exp\left( -\frac{(t - \mu_{w, c})^2}{2 \sigma_{w, c}^2} \right) + B_c(t) + \xi_c(t)$$
where:
- $A_{w, c}$ governs the lead-specific peak voltage amplitude (in millivolts),
- $\mu_{w, c}$ dictates the temporal onset offset relative to the R-wave peak (in seconds),
- $\sigma_{w, c}$ specifies the wave duration (dispersion),
- $B_c(t) = A_{\text{drift}} \sin(2\pi f_{\text{resp}} t + \phi_c)$ models respiratory baseline wander at $f_{\text{resp}} = 0.15\text{ Hz}$, and
- $\xi_c(t) \sim \mathcal{N}(0, \sigma_{\text{EMG}}^2)$ injects high-frequency electromyographic interference.

### 1.2 Pathological Morphological Calibration
Each diagnostic superclass is calibrated to strictly reflect standardized cardiology diagnostic criteria:
1. **Conduction Disturbance (CD):** Prolonged ventricular activation time with widened QRS complex ($\sigma_{\text{QRS}} \ge 120\text{ ms}$), slurred notched R waves in lateral leads (I, aVL, V5, V6), and discordant secondary T-wave repolarization.
2. **Hypertrophy (HYP):** Pathological voltage criteria satisfying the Sokolow-Lyon index ($S_{\text{V1}} + R_{\text{V5/V6}} \ge 3.5\text{ mV}$) and Cornell voltage, accompanied by downsloping ST-segment depression and asymmetrical lateral T-wave inversion (strain pattern).
3. **Myocardial Infarction (MI):** Evolution of acute transmural ischemia with localized J-point ST-segment elevation ($> 0.20\text{ mV}$ in contiguous precordial or inferior leads) and wide, deep pathological Q waves ($\text{duration} \ge 40\text{ ms}$, $\text{depth} > 25\%\text{ R-wave}$).
4. **Normal Sinus Rhythm (NORM):** Narrow QRS ($< 100\text{ ms}$), regular PR intervals ($120\text{--}200\text{ ms}$), isoelectric ST segments, and upright concordant T waves.
5. **ST/T Changes (STTC):** Sub-endocardial ischemic alterations characterized by horizontal or downsloping ST depression ($\ge 0.05\text{ mV}$) and deep, symmetrical T-wave inversions without QRS prolongation.

### 1.3 Dataset Splitting Protocol
To ensure zero data leakage, the 7,500 records were partitioned deterministically into stratified splits:
- **Training Set (70%):** 5,250 records (1,050 records per class)
- **Validation Set (15%):** 1,125 records (225 records per class)
- **Held-Out Test Set (15%):** 1,125 records (225 records per class)

The held-out test dataset remained completely frozen throughout hyperparameter optimization and architecture selection, reserved strictly for final centralized and federated evaluation.

---

## 2. Experimental Hyperparameters and Optimization

All models were implemented in PyTorch 2.14.1 and executed on a standardized CPU workstation environment (Intel Core i5, Python 3.11.9, Windows 11).

| Hyperparameter / Specification | Centralized Baseline | Federated Simulation (FedAvg & Fed-CWA) |
| :--- | :---: | :---: |
| **Number of Simulated Clients ($K$)** | 1 (Centralized) | 5 Hospital Nodes |
| **Client Partitioning Distribution** | Uniform | Dirichlet Non-IID ($\alpha = 0.5$) & Uniform (IID) |
| **Communication Rounds ($T$)** | N/A | 10 Rounds |
| **Local Client Epochs ($E$)** | N/A | 2 Local Epochs per Round |
| **Local Batch Size ($B$)** | 64 | 32 |
| **Base Optimizer** | AdamW | AdamW (Local) |
| **Initial Learning Rate ($\eta$)** | $1.0 \times 10^{-3}$ | $1.0 \times 10^{-3}$ |
| **Weight Decay** | $1.0 \times 10^{-3}$ | $1.0 \times 10^{-3}$ |
| **Learning Rate Scheduler** | CosineAnnealingLR ($T_{\max}=15$) | Step decay per round ($\gamma = 0.95$) |
| **Label Smoothing ($\epsilon_{\text{smooth}}$)** | 0.04 | 0.04 |
| **Loss Function** | Class-Weighted Cross-Entropy | Dynamic Inverse-Frequency Loss ($w_c^k$) |
| **Client Aggregation Strategy** | Sample-Weighted Server Pooling | Shannon Entropy Diversity Weighting (Fed-CWA) |
| **Random Seed** | 42 | 42 |

---

## 3. Evaluation Metrics and Verification Protocols

### 3.1 Classification Performance Metrics
Model discrimination was evaluated across the 1,125 held-out test samples using:
- **Overall Accuracy:** $\frac{\sum_c \text{TP}_c}{N}$
- **Macro-Averaged Precision:** $\frac{1}{C} \sum_{c=1}^C \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}$
- **Macro-Averaged Recall (Sensitivity):** $\frac{1}{C} \sum_{c=1}^C \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$
- **Macro-Averaged F1-Score:** $\frac{2 \times \text{Macro Precision} \times \text{Macro Recall}}{\text{Macro Precision} + \text{Macro Recall}}$
- **Weighted F1-Score:** $\sum_{c=1}^C \frac{n_c}{N} \text{F1}_c$
- **Receiver Operating Characteristic Area Under Curve (ROC-AUC):** Macro-averaged One-vs-Rest (OvR) trapezoidal integration.
- **Precision-Recall Area Under Curve (PR-AUC):** Macro-averaged average precision score across all classes.

### 3.2 Explainable AI (XAI) Attribution Sanity Metrics
- **Mean Peak Attribution Time ($t_{\text{peak}}$):** Timestamp (in seconds) corresponding to $\text{argmax}_t M^c(t)$.
- **Salience Coverage Percentage:** Proportion of timepoints exhibiting normalized attribution $> 0.45$.
- **Perturbation Stability Coefficient ($r_{\text{stability}}$):** Pearson correlation between baseline attribution and attribution generated under Gaussian noise perturbation ($\sigma = 0.015$, averaged across 5 trials).

### 3.3 Medical RAG Evaluation Suite
- **Mean Reciprocal Rank (MRR):** Reciprocal rank of the first relevant guideline chunk across in-domain diagnostic queries ($Q_{\text{in}} = 8$).
- **Precision@3:** Proportion of top-3 retrieved passages that contain authentic diagnostic criteria matching the query pathology.
- **Out-of-Domain Refusal Accuracy:** Verification that adversarial or non-cardiac queries ($Q_{\text{out}} = 4$) trigger `REFUSAL_INSUFFICIENT_EVIDENCE` with 100% accuracy under relevance threshold $\tau = 0.10$.

