# Limitations and Ethical Considerations

While the proposed framework establishes a verified, privacy-preserving, and explainable pipeline for automated 12-lead electrocardiogram diagnosis, several scientific, technical, and clinical limitations must be explicitly addressed.

---

## 1. Synthetic Physiological Waveforms vs. Real-World Clinical Telemetry

The experimental evaluations in this study were conducted on a standardized benchmark of 7,500 records synthesized using physiologically parameterized Gaussian waveforms and empirical noise models. Although this approach provides deterministic control over morphological deviations and eliminates demographic confounding, synthetic signals inherently simplify real-world clinical complexity:
- **Noise Diversity:** Real-world hospital telemetry is corrupted by complex non-stationary artifacts, including patient motion, intermittent loose-lead contact, electrosurgical interference, and baseline drift resulting from diaphragmatic motion during mechanical ventilation.
- **Anatomical Variability:** Human thoracic anatomy, heart orientation, body mass index (BMI), and chest wall impedance introduce inter-patient voltage variations that cannot be fully replicated through static Gaussian models.

Consequently, while the algorithmic superiority of **Fed-CWA**, the attribution stability of **1D Grad-CAM**, and the grounding fidelity of the **Medical RAG** pipeline are mathematically validated on this benchmark, prospective validation on full clinical cohorts (such as the 21,799-record PhysioNet PTB-XL dataset) remains mandatory prior to translational bedside deployment.

---

## 2. Single-Label Mutual Exclusivity vs. Clinical Multi-Label Co-Morbidity

In real-world clinical cardiology, electrocardiographic pathologies are rarely mutually exclusive:
- A patient presenting with acute Myocardial Infarction (**MI**) may simultaneously exhibit pre-existing Left Bundle Branch Block (**CD**) or severe Left Ventricular Hypertrophy (**HYP**).
- Conduction disturbances frequently induce secondary repolarization abnormalities (**STTC**).

In our benchmark, following standard classification conventions, each recording is assigned to exactly one dominant diagnostic superclass. While this formulation provides clean evaluation metrics and prevents ambiguous label assignment, it oversimplifies clinical diagnostic reality. Extending the federated objective and 1D Grad-CAM attribution framework to **multi-label multi-task formulation** represents an essential avenue for future research.

---

## 3. Communication Synchrony and Differential Privacy Guarantees

Our decentralized federated learning experiments assume synchronous communication rounds with full participation across all $K = 5$ simulated hospital clients. In real-world multi-center hospital consortia:
- **Asynchronous Networks & Stragglers:** Hospital nodes operate under heterogeneous compute resources and varying institutional bandwidths.
- **Client Dropout:** Clinical servers may experience unexpected downtime or network partition events during federated rounds.
- **Differential Privacy (DP):** Although raw patient waveforms are never transmitted to the central server, advanced membership inference and model inversion attacks can theoretically reconstruct training sample features from shared gradient updates. Future iterations must integrate formal Differential Privacy mechanisms ($\epsilon, \delta$) and secure multi-party computation (SMPC) to guarantee mathematical defense against gradient reconstruction.

---

## 4. Scope and Dynamism of the Clinical RAG Knowledge Base

The clinical knowledge base currently indexes consensus recommendations from the American Heart Association (AHA/ACCF/HRS) and the European Society of Cardiology (ESC). While these documents cover the overwhelming majority of adult diagnostic criteria:
- **Rare Arrhythmias and Genetic Channelopathies:** Inherited conditions (e.g., Brugada syndrome, Long QT syndromes, Arrhythmogenic Right Ventricular Cardiomyopathy [ARVC]) are outside the current indexed scope.
- **Pediatric Electrocardiography:** Pediatric heart rates, axis deviations, and QRS durations differ dramatically from adult norms and require dedicated age-stratified criteria.
- **Dynamic Guideline Evolution:** Clinical consensus guidelines are revised periodically (e.g., every 3–5 years). The RAG retrieval pipeline must be coupled with an automated document versioning and re-indexing pipeline to prevent clinical obsolescence.

---

## 5. Ethical and Regulatory Considerations

Automated artificial intelligence models deployed in high-acuity cardiovascular medicine are classified as Class IIa or Class IIb medical device software under the European Union Medical Device Regulation (EU MDR) and the US Food and Drug Administration (FDA) guidelines:
- **Adjunctive Decision Support:** The proposed system is explicitly designed as a clinical decision-support tool (CDST) to aid emergency physicians and triage nurses. It must never operate autonomously or replace formal angiographic, echocardiographic, or electrophysiological evaluation.
- **Accountability:** Clinical responsibility for therapeutic decisions (e.g., primary percutaneous coronary intervention or thrombolytic administration) remains exclusively with the licensed treating physician.

