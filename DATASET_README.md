# ECG Cardiac Disease Prediction - Dataset Documentation

## 1. Dataset Scale & Specifications
- **Total Dataset Size:** **7,500 standardized synthetic 12-lead ECG benchmark records** (1,500 records per class), generated via Gaussian wave parameterization in `dataset/create_dataset.py` to match the 5-superclass schema of PhysioNet PTB-XL.
- **Sampling Frequency:** 100 Hz (1,000 discrete temporal observations per lead over 10 seconds).
- **Clinical Leads (12 Standard Leads):**
  `['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']`
- **Signal Shape per Record:** `(1000, 12)` (1,000 timepoints $\times$ 12 leads), transposed to `(12, 1000)` inside the 1D-CNN.
- **Normalization:** Per-record lead-wise zero-mean, unit-variance standardization ($\mu = 0.0000, \sigma = 1.0000$).
- **Real Clinical Dataset Support:** Use `src/ptbxl_loader.py` to ingest an extracted PhysioNet PTB-XL archive using official patient-wise `strat_fold` splits (Folds 1–8 train, Fold 9 val, Fold 10 test).

---

## 2. Train / Validation / Test Splits

| Split | Percentage | Number of Samples | Stored File Location |
| :--- | :---: | :---: | :--- |
| **Training Set** | 70% | **5,250 records** | `dataset/X_train.npy`, `dataset/y_train.npy` |
| **Validation Set** | 15% | **1,125 records** | `dataset/X_val.npy`, `dataset/y_val.npy` |
| **Held-Out Test Set** | 15% | **1,125 records** | `dataset/X_test.npy`, `dataset/y_test.npy` & project root `X_test.npy`, `y_test.npy` |
| **Total** | **100%** | **7,500 records** | |

---

## 3. Diagnostic Class Definitions & Held-Out Test Set Distribution

The held-out test dataset evaluates **1,125 samples** across the 5 target classes:

| Class Index | Class Code | Clinical Diagnostic Meaning | Test Sample Count | Accuracy / Recall | Precision | F1-Score |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **0** | **CD** | Conduction Disturbance (Bundle Branch Block) | 227 | 96.04% | 100.00% | 97.98% |
| **1** | **HYP** | Hypertrophy (Ventricular Wall Enlargement) | 228 | 95.61% | 100.00% | 97.76% |
| **2** | **MI** | Myocardial Infarction (STEMI / Ischemia) | 232 | 94.40% | 100.00% | 97.12% |
| **3** | **NORM** | Normal ECG (Normal Sinus Rhythm) | 203 | 100.00% | 84.23% | 91.44% |
| **4** | **STTC** | ST/T Changes (Repolarization Strain) | 235 | 97.45% | 100.00% | 98.71% |
| **Total** | | **Overall Benchmark** | **1,125** | **96.62%** | **96.85%** | **96.60%** |

---

## 4. Benchmark Public Dataset Sources & Download Links (>7,000 Samples)
For research paper literature citations and independent validation, the following clinical 12-lead databases are recommended:

1. **Chapman-Shaoxing 12-Lead ECG Database (10,646 patients):**
   * Source: *Nature Scientific Data* (Zheng et al., 2020)
   * PhysioNet URL: [https://physionet.org/content/ecg-arrhythmia/1.0.0/](https://physionet.org/content/ecg-arrhythmia/1.0.0/)
   * Download Size: ~500 MB (Full 12-lead waveforms).

2. **PTB-XL Electrocardiography Dataset (21,799 clinical records):**
   * Source: *Nature Scientific Data* (Wagner et al., 2020)
   * PhysioNet URL: [https://physionet.org/content/ptb-xl/1.0.3/](https://physionet.org/content/ptb-xl/1.0.3/)
   * Download Link: [Download PTB-XL Archive](https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip)
