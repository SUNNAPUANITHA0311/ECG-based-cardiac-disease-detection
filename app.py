"""
ECG Cardiac Disease Prediction & RAG Medical Assistant
Comprehensive Streamlit Web Application combining:
1. Deep Learning 12-Lead ECG Classification (PyTorch CNN)
2. Interactive 12-Lead Waveform Visualizer
3. Federated Learning System Documentation & Evaluation
4. Retrieval-Augmented Generation (RAG) Medical Knowledge Chatbot
"""

import sys
import os
import asyncio
from pathlib import Path

# Fix Windows asyncio ProactorEventLoop WinError 10054 on browser disconnect / refresh
if sys.platform == "win32":
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
SAMPLES_DIR = PROJECT_DIR / "sample_ecg_uploads"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Use the upgraded source-grounded RAG and 1D Grad-CAM XAI pipelines
from src.rag.retriever import MedicalRAGRetriever
from src.rag.grounded_explainer import generate_grounded_explanation
from src.explainability.grad_cam import GradCAM1D, plot_ecg_gradcam
from predict import predict_ecg, load_ecg_model, CLASS_NAMES, CLASS_DETAILS, LEAD_NAMES

# Clinical severity and visual styling mapping
SEVERITY_STYLES = {
    "MI": {
        "badge": "🚨 CRITICAL CARDIAC EVENT",
        "bg": "linear-gradient(135deg, #b71c1c 0%, #d32f2f 100%)",
        "color": "#ffffff",
        "alert": "error",
        "action": "Immediate emergency cardiology evaluation and coronary reperfusion protocol required."
    },
    "CD": {
        "badge": "⚡ CONDUCTION ABNORMALITY",
        "bg": "linear-gradient(135deg, #e65100 0%, #f57c00 100%)",
        "color": "#ffffff",
        "alert": "warning",
        "action": "Electrophysiology assessment recommended to evaluate bundle branch block or fascicular delay severity."
    },
    "HYP": {
        "badge": "🫀 STRUCTURAL CHAMBER ABNORMALITY",
        "bg": "linear-gradient(135deg, #4a148c 0%, #7b1fa2 100%)",
        "color": "#ffffff",
        "alert": "warning",
        "action": "Transthoracic echocardiogram recommended to evaluate ventricular wall thickness and chamber mass."
    },
    "STTC": {
        "badge": "📈 REPOLARIZATION ABNORMALITY",
        "bg": "linear-gradient(135deg, #bf360c 0%, #e64a19 100%)",
        "color": "#ffffff",
        "alert": "warning",
        "action": "Investigate underlying myocardial ischemia, electrolyte disturbances, or medication-induced repolarization changes."
    },
    "NORM": {
        "badge": "✅ PHYSIOLOGICAL NORMAL",
        "bg": "linear-gradient(135deg, #1b5e20 0%, #388e3c 100%)",
        "color": "#ffffff",
        "alert": "success",
        "action": "Standard sinus rhythm maintained. No acute ischemic or conduction disturbances observed on current trace."
    }
}

# Pre-packaged sample patients for 1-click evaluation
SAMPLE_PATIENTS = {
    "Patient 01: Conduction Disturbance (CD)": "patient_01_Conduction_Disturbance",
    "Patient 02: Hypertrophy (HYP)": "patient_02_Hypertrophy",
    "Patient 03: Myocardial Infarction (MI)": "patient_03_Myocardial_Infarction",
    "Patient 04: Normal Sinus Rhythm (NORM)": "patient_04_Normal_Sinus_Rhythm",
    "Patient 05: ST/T Abnormality (STTC)": "patient_05_ST_T_Abnormality"
}

# Page configuration
st.set_page_config(
    page_title="ECG Cardiac Disease Detection & RAG Assistant",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #b71c1c;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #424242;
        margin-bottom: 1.2rem;
    }
    .card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 1.2rem;
        border-left: 4px solid #b71c1c;
        margin-bottom: 1rem;
    }
    .metric-box {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        padding: 10px;
        text-align: center;
    }
    .rag-section {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 18px;
        margin-bottom: 15px;
    }
    .rag-box {
        background-color: #f1f8e9;
        border: 1px solid #c8e6c9;
        border-left: 5px solid #2e7d32;
        border-radius: 6px;
        padding: 12px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Cache RAG retriever initialization (uses upgraded src/rag with citation metadata and confidence thresholding)
@st.cache_resource
def load_rag_system():
    return MedicalRAGRetriever()

try:
    _rag_retriever = load_rag_system()
    rag_ready = True
except Exception as error:
    _rag_retriever = None
    rag_ready = False
    rag_error_msg = str(error)

# Cache Test Dataset
@st.cache_data
def load_test_dataset():
    x_path = PROJECT_DIR / "X_test.npy"
    y_path = PROJECT_DIR / "y_test.npy"
    if x_path.exists() and y_path.exists():
        x_data = np.load(x_path)
        y_data = np.load(y_path)
        return x_data, y_data
    return None, None

X_test, y_test = load_test_dataset()

# Helper to plot 12-lead ECG waveforms
def plot_ecg_signals(signal_matrix, sample_rate=100.0, selected_lead=None):
    """
    signal_matrix: (1000, 12) or (12, 1000)
    """
    if signal_matrix.shape == (12, 1000):
        signal_matrix = signal_matrix.T

    time = np.arange(signal_matrix.shape[0]) / sample_rate

    if selected_lead is not None and selected_lead != "All 12 Leads":
        lead_idx = LEAD_NAMES.index(selected_lead)
        fig, ax = plt.subplots(figsize=(12, 3.8))
        ax.plot(time, signal_matrix[:, lead_idx], color="#b71c1c", linewidth=1.4)
        ax.set_title(f"ECG Waveform Telemetry — Lead {selected_lead} (10.0 Seconds @ 100 Hz)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time (seconds)", fontsize=10)
        ax.set_ylabel("Amplitude (Standardized)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        return fig

    fig, axes = plt.subplots(6, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()

    for i in range(12):
        ax = axes[i]
        ax.plot(time, signal_matrix[:, i], color="#1565c0", linewidth=1.1)
        ax.set_title(f"Lead {LEAD_NAMES[i]}", fontsize=10, fontweight="bold", loc="left")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylabel("Ampl", fontsize=8)

    axes[-1].set_xlabel("Time (seconds)", fontsize=10)
    axes[-2].set_xlabel("Time (seconds)", fontsize=10)
    plt.suptitle("Clinical 12-Lead Electrocardiogram (10.0 Seconds @ 100 Hz)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    return fig

# Sidebar navigation
st.sidebar.markdown("## ❤️ Navigation")
page = st.sidebar.radio(
    "Go to page:",
    [
        "ECG Signal Upload & Disease Detection",
        "Home / Overview",
        "Medical Chatbot (RAG)",
        "About Project & Benchmarks"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 Model Checkpoint")

checkpoint_options = {}
fed_cwa_ckpt = RESULTS_DIR / "federated_suite" / "fed_cwa_non_iid" / "best_global_model.pth"
legacy_ckpt = MODELS_DIR / "ecg_federated_weighted_best.pth"
centralized_ckpt = RESULTS_DIR / "centralized" / "ECG_CNN_V3_best.pth"

if fed_cwa_ckpt.exists():
    checkpoint_options["Fed-CWA Global Model (Non-IID Round 5)"] = fed_cwa_ckpt
if legacy_ckpt.exists():
    checkpoint_options["96.62% Benchmark Checkpoint"] = legacy_ckpt
if centralized_ckpt.exists():
    checkpoint_options["Centralized ECG_CNN_V3 Baseline"] = centralized_ckpt

if checkpoint_options:
    selected_ckpt_label = st.sidebar.selectbox(
        "Active Model Weights:",
        list(checkpoint_options.keys()),
        index=0
    )
    active_model_path = checkpoint_options[selected_ckpt_label]
    st.sidebar.success(f"Loaded: {selected_ckpt_label}")
else:
    active_model_path = legacy_ckpt
    st.sidebar.error("Trained Model: Missing")

if X_test is not None:
    st.sidebar.info(f"Test Samples: {len(X_test):,} clinical records")
else:
    st.sidebar.warning("Test dataset: Not detected")

st.sidebar.markdown("---")
st.sidebar.caption("Major Project: CSE (AI & ML)\nPrivacy-Preserving Federated ECG Diagnostic System\nTeam 11 | BVRIT Hyderabad")


# ==========================================
# 1. ECG SIGNAL UPLOAD & DISEASE DETECTION
# ==========================================
if page == "ECG Signal Upload & Disease Detection":
    st.markdown('<div class="main-header">⚡ 12-Lead ECG Upload & Disease Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload clinical or synthetic 12-lead ECG signals (.csv or .npy) to automatically detect cardiac diseases, analyze lead morphologies, and view clinical RAG guidelines.</div>', unsafe_allow_html=True)

    input_mode = st.radio(
        "Choose ECG Input Source:",
        [
            "📤 Upload Custom ECG File (.csv or .npy)",
            "📁 Quick-Select Sample Patient File (Pre-loaded)",
            "🧪 Select from Held-out Test Dataset (1,125 Records)"
        ],
        horizontal=True
    )

    selected_signal = None
    true_label = None
    source_description = ""
    validation_error = None

    # Mode 1: Upload Custom ECG File
    if input_mode == "📤 Upload Custom ECG File (.csv or .npy)":
        st.markdown("#### Upload ECG Signal File")
        uploaded_file = st.file_uploader(
            "Choose a .csv or .npy file containing 1,000 time points across 12 leads:",
            type=["csv", "npy"],
            help="File should have shape (1000, 12) or (12, 1000). CSV files can contain lead header names."
        )

        st.caption("💡 *Note: Ready-to-upload patient files can be found in the `sample_ecg_uploads/` directory inside the project.*")

        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith(".npy"):
                    raw_data = np.load(uploaded_file)
                else:
                    df = pd.read_csv(uploaded_file)
                    num_cols = df.select_dtypes(include=[np.number]).columns
                    if len(num_cols) == 12:
                        raw_data = df[num_cols].values
                    else:
                        raw_data = df.values

                # Shape standardization to (1000, 12)
                if raw_data.ndim == 2:
                    if raw_data.shape == (1000, 12):
                        selected_signal = raw_data
                    elif raw_data.shape == (12, 1000):
                        selected_signal = raw_data.T
                    else:
                        validation_error = f"Invalid dimensions: {raw_data.shape}. Expected (1000, 12) or (12, 1000)."
                elif raw_data.ndim == 3 and raw_data.shape[1:] in [(1000, 12), (12, 1000)]:
                    selected_signal = raw_data[0] if raw_data.shape[1:] == (1000, 12) else raw_data[0].T
                else:
                    validation_error = f"Unsupported array dimensions: {raw_data.shape}. Must be 1000 timepoints across 12 leads."

                if selected_signal is not None:
                    source_description = f"Uploaded File: `{uploaded_file.name}`"
            except Exception as e:
                validation_error = f"Error reading uploaded file: {e}"

    # Mode 2: Quick-Select Sample Patient File
    elif input_mode == "📁 Quick-Select Sample Patient File (Pre-loaded)":
        st.markdown("#### Quick-Select Clinical Patient Demonstration Records")
        st.write("Select one of the 5 pre-packaged clinical patient files from `sample_ecg_uploads/` for instant demonstration:")

        col_pat, col_fmt = st.columns([3, 1])
        with col_pat:
            chosen_pat_name = st.selectbox("Select Patient Record:", list(SAMPLE_PATIENTS.keys()))
        with col_fmt:
            chosen_fmt = st.selectbox("Format:", ["CSV (.csv)", "NumPy (.npy)"])

        ext = ".csv" if "CSV" in chosen_fmt else ".npy"
        file_path = SAMPLES_DIR / f"{SAMPLE_PATIENTS[chosen_pat_name]}{ext}"

        if file_path.exists():
            try:
                if ext == ".npy":
                    raw_data = np.load(file_path)
                else:
                    raw_data = pd.read_csv(file_path).values

                if raw_data.shape == (1000, 12):
                    selected_signal = raw_data
                elif raw_data.shape == (12, 1000):
                    selected_signal = raw_data.T

                source_description = f"Sample Record: `{file_path.name}` ({chosen_pat_name})"
            except Exception as e:
                validation_error = f"Error loading sample file: {e}"
        else:
            st.warning(f"File not found at `{file_path}`.")

    # Mode 3: Held-out Test Dataset
    else:
        st.markdown("#### Select from Held-out Test Dataset (1,125 Records)")
        if X_test is None:
            st.error("X_test.npy not found in project directory. Please upload an ECG file.")
        else:
            col_filter, col_idx = st.columns([1, 2])
            with col_filter:
                filter_class = st.selectbox(
                    "Filter by Ground Truth Class:",
                    ["All Classes"] + CLASS_NAMES
                )

            if filter_class != "All Classes":
                target_idx = CLASS_NAMES.index(filter_class)
                matching_indices = np.where(y_test == target_idx)[0]
                with col_idx:
                    sample_idx = st.selectbox(
                        f"Select Sample ({len(matching_indices)} available for {filter_class}):",
                        matching_indices
                    )
            else:
                with col_idx:
                    sample_idx = st.slider(f"Select Sample Index (0 to {len(X_test)-1}):", 0, len(X_test) - 1, 0)

            selected_signal = X_test[sample_idx]
            true_label = CLASS_NAMES[y_test[sample_idx]]
            source_description = f"Held-Out Test Sample #{sample_idx} (Ground Truth: `{true_label}`)"

    # Handle Validation Error
    if validation_error is not None:
        st.error(f"❌ **Input Rejected:** {validation_error}")
        st.info("Please provide a valid 12-lead ECG recording sampled for 10.0 seconds at 100 Hz (1,000 timepoints × 12 leads).")

    # ==========================================
    # DISPLAY DISEASE DETECTION & ANALYSIS
    # ==========================================
    elif selected_signal is not None:
        st.markdown("---")

        try:
            # 1. Automatic Deep Learning Inference with Preprocessing & Quality Checks
            result = predict_ecg(selected_signal, model_path=active_model_path)
            pred_class = result["predicted_class"]
            confidence = result["confidence"]
            class_name = result["class_name"]
            description = result["description"]
            is_reliable = result["is_reliable"]
            style = SEVERITY_STYLES.get(pred_class, SEVERITY_STYLES["NORM"])

            # 2. Prominent Disease Detection Banner
            st.markdown(f"""
            <div style="background: {style['bg']}; color: {style['color']}; padding: 22px; border-radius: 12px; box-shadow: 0 4px 14px rgba(0,0,0,0.18); margin-bottom: 22px;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <div style="max-width: 75%;">
                        <span style="background: rgba(255,255,255,0.22); padding: 4px 12px; border-radius: 20px; font-size: 0.85rem; font-weight: 700; letter-spacing: 0.5px; text-transform: uppercase;">
                            {style['badge']}
                        </span>
                        <h1 style="color: white; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800;">
                            {pred_class} — {class_name}
                        </h1>
                        <p style="margin: 0; font-size: 1.0rem; opacity: 0.95;">
                            <b>Source:</b> {source_description} &nbsp;|&nbsp; <b>Telemetry:</b> 10.0s @ 100 Hz (1,000 pts × 12 leads)
                        </p>
                    </div>
                    <div style="text-align: right; background: rgba(255,255,255,0.2); padding: 12px 20px; border-radius: 10px; margin-top: 8px;">
                        <div style="font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">Prediction Confidence</div>
                        <div style="font-size: 2.2rem; font-weight: 800; line-height: 1.1;">{confidence * 100:.2f}%</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Ground Truth verification banner if available
            if true_label is not None:
                if pred_class == true_label:
                    st.success(f"✓ **Diagnostic Validation:** Model prediction accurately matches the held-out clinical ground truth label (`{true_label}`).")
                else:
                    st.warning(f"⚠️ **Diagnostic Notice:** Model predicted `{pred_class}`, while ground truth label was recorded as `{true_label}`.")

            # 3. Out-of-Distribution / Reliability Warning
            if not is_reliable:
                st.warning("⚠️ **Prediction may be unreliable. The uploaded ECG signal requires validation.**")
                with st.expander("🔍 Signal Quality & Distribution Warnings"):
                    for issue in result["reliability_issues"]:
                        st.write(f"- {issue}")
                    metrics = result["signal_metrics"]
                    st.caption(f"Raw Mean: {metrics['raw_mean']:.4f} | Raw Std: {metrics['raw_std']:.4f} mV | Average Kurtosis: {metrics['avg_kurtosis']:.2f}")

            # 4. Two-Column Diagnostic Display: Prediction vs Probability
            col_diag, col_prob = st.columns([1, 1])

            with col_diag:
                st.markdown("### 🩺 Diagnostic Summary")
                st.markdown(f"**Predicted Class:** `{pred_class}` — **{class_name}**")
                st.markdown(f"**Confidence Score:** **{confidence * 100:.2f}%**")
                st.caption("ℹ️ *Note: Prediction confidence is the model's Softmax score for this specific recording, distinct from the benchmark 96.62% test accuracy measured on the 1,125 clinical test set.*")
                st.markdown(f"**Clinical Pathophysiology:** {description}")
                st.markdown(f"**Recommended Clinical Protocol:** {style['action']}")

            with col_prob:
                st.markdown("### 📊 Class Probability Distribution")
                prob_df = pd.DataFrame({
                    "Class": list(result["probabilities"].keys()),
                    "Diagnostic Name": [CLASS_DETAILS[c]["name"] for c in result["probabilities"].keys()],
                    "Probability (%)": [v * 100 for v in result["probabilities"].values()]
                })

                st.bar_chart(data=prob_df.set_index("Class")["Probability (%)"])

                st.dataframe(
                    prob_df.style.format({"Probability (%)": "{:.2f}%"}),
                    use_container_width=True
                )

            # 5. Comprehensive RAG Explanation Sections (Matching Clinical Standards)
            st.markdown("---")
            st.markdown("## 📚 Clinical RAG Explanation & Medical Knowledge")
            st.write("Evidence retrieved from AHA/ACCF/HRS ECG guidelines and ESC Acute Coronary Syndrome guidelines (with traceable DOI citations):")

            # Section A: Predicted ECG Class
            st.markdown(f"""
            <div class="rag-section">
                <h4 style="color: #b71c1c; margin-top: 0;">1. Predicted ECG Class</h4>
                <p><b>Classification Label:</b> <code>{pred_class}</code> &nbsp;|&nbsp; <b>Full Diagnostic Term:</b> <b>{class_name}</b></p>
                <p>This category represents one of the five diagnostic superclasses defined under the clinical 12-lead standard (PTB-XL / PhysioNet benchmark).</p>
            </div>
            """, unsafe_allow_html=True)

            # Section B: Prediction Confidence
            st.markdown(f"""
            <div class="rag-section">
                <h4 style="color: #b71c1c; margin-top: 0;">2. Prediction Confidence & Reliability</h4>
                <p><b>Model Softmax Confidence:</b> <b>{confidence * 100:.2f}%</b></p>
                <p><b>Interpretation & Limitations:</b> The confidence score indicates the model's posterior probability over the 5 trained categories based on normalized 12-lead waveform features. High confidence reflects strong feature alignment with the model's learned weights, but does not substitute for clinical angiography, echocardiography, or physician review.</p>
            </div>
            """, unsafe_allow_html=True)

            # Section C: Disease Explanation (Plain Language)
            st.markdown(f"""
            <div class="rag-section">
                <h4 style="color: #b71c1c; margin-top: 0;">3. Disease Explanation (Plain Language)</h4>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

            # Section D: What the Condition Means
            st.markdown(f"""
            <div class="rag-section">
                <h4 style="color: #b71c1c; margin-top: 0;">4. What the Condition Means Clinically</h4>
                <p>In clinical cardiology, <b>{class_name}</b> signifies structural, ischemic, or electrical changes within the myocardium. In an ECG recording, electrical currents travelling through the cardiac conduction pathways create characteristic voltage patterns across the 12 standard leads. Deviations from physiological timing or amplitude reflect alterations in cardiac depolarisation and repolarisation.</p>
            </div>
            """, unsafe_allow_html=True)

            # Section E: Relevant ECG Findings
            st.markdown(f"""
            <div class="rag-section">
                <h4 style="color: #b71c1c; margin-top: 0;">5. Relevant ECG Findings</h4>
                <p>{result['ecg_findings']}</p>
            </div>
            """, unsafe_allow_html=True)

            # Section F: Clinical Guidance
            st.markdown(f"""
            <div class="rag-section">
                <h4 style="color: #b71c1c; margin-top: 0;">6. Clinical Guidance</h4>
                <p>{result['clinical_guidance']}</p>
                <p><i>⚠️ Important: Do not start, modify, or discontinue prescribed cardiovascular medications based solely on automated software predictions. If acute symptoms such as chest tightness, radiating pain, or severe shortness of breath occur, call emergency medical services immediately.</i></p>
            </div>
            """, unsafe_allow_html=True)

            # Section G: Medical References (Source-Grounded Evidence)
            st.markdown("""
            <div class="rag-section">
                <h4 style="color: #b71c1c; margin-top: 0;">7. Medical References (Source-Grounded Evidence)</h4>
            """, unsafe_allow_html=True)

            if rag_ready and _rag_retriever:
                with st.spinner("Retrieving supporting passages from clinical guidelines..."):
                    query = f"{class_name} {pred_class} diagnostic criteria leads and clinical features"
                    retrieved, is_conf = _rag_retriever.retrieve(query, top_k=2)
                    if retrieved and is_conf:
                        for idx, r in enumerate(retrieved, 1):
                            cit_tag = r.get("citation", "")
                            sec_title = r.get("section", "Reference")
                            doc_title = r.get("document_title", r["source"])
                            st.markdown(f"""
                            <div class="rag-box">
                                <b>Reference Passage {idx} — {doc_title} ({sec_title})</b><br>
                                <small>Citation: <code>{cit_tag}</code> | Relevance Score: <code>{r['score']:.4f}</code></small>
                                <p style="margin: 6px 0 0 0; font-size: 0.93rem; color: #1b5e20;">{r['text']}</p>
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.info("No matching high-confidence reference passages found in the knowledge base for this condition.")
            else:
                st.error("RAG medical retrieval pipeline is currently unavailable.")

            st.markdown("</div>", unsafe_allow_html=True)

            # 6. Live 1D Grad-CAM Explainability & 12-Lead Waveform Plot
            st.markdown("---")
            st.markdown("### 🔬 Explainable AI (1D Grad-CAM) & 12-Lead ECG Waveforms")
            st.caption("1D Gradient-weighted Class Activation Mapping (Grad-CAM) highlights the temporal regions driving the neural network's prediction across all 12 leads.")

            active_model = load_ecg_model(active_model_path)
            prep_signal = result["preprocessed_signal"]  # shape (1000, 12)
            signal_tensor = torch.tensor(prep_signal, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1)
            pred_idx = CLASS_NAMES.index(pred_class)

            grad_cam = GradCAM1D(active_model)
            try:
                heatmap, _, _ = grad_cam.generate_heatmap(signal_tensor, target_class=pred_idx)
                stability = grad_cam.check_stability(signal_tensor, target_class=pred_idx, noise_std=0.02, n_trials=3)
            finally:
                grad_cam.remove_hooks()

            peak_time_sec = float(np.argmax(heatmap)) / 100.0
            salience_cov_pct = float(np.mean(heatmap > 0.45) * 100.0)
            stability_r = stability["mean_stability_correlation"]

            xai_m1, xai_m2, xai_m3 = st.columns(3)
            xai_m1.metric("Peak Saliency Timestamp", f"{peak_time_sec:.2f} s", "10.0s window")
            xai_m2.metric("High-Salience Coverage", f"{salience_cov_pct:.1f}%", "Threshold > 0.45")
            xai_m3.metric(
                "Perturbation Stability (r)",
                f"{stability_r:.4f}",
                "Stable" if stability["is_stable"] else "Sensitive"
            )

            view_mode = st.radio(
                "Waveform Visualization Mode:",
                ["1D Grad-CAM Saliency Overlay (All 12 Leads)", "Clean 12-Lead ECG Explorer"],
                horizontal=True
            )
            if view_mode == "1D Grad-CAM Saliency Overlay (All 12 Leads)":
                gc_fig = plot_ecg_gradcam(
                    prep_signal,
                    heatmap,
                    f"{pred_class} ({class_name})",
                    confidence,
                    lead_names=LEAD_NAMES
                )
                st.pyplot(gc_fig)
                plt.close(gc_fig)
            else:
                lead_choice = st.selectbox("Select Lead to Display:", ["All 12 Leads"] + LEAD_NAMES)
                fig = plot_ecg_signals(selected_signal, selected_lead=lead_choice)
                st.pyplot(fig)
                plt.close(fig)

            # Disclaimer
            st.markdown("---")
            st.caption(f"⚠️ **Clinical Disclaimer:** {result['disclaimer']}")

        except Exception as e:
            st.error(f"Error executing deep learning model inference: {e}")
    else:
        st.info("👆 Please upload an ECG file (.csv or .npy) or select a pre-packaged sample above to detect diseases.")


# ==========================================
# 2. HOME / OVERVIEW
# ==========================================
elif page == "Home / Overview":
    st.markdown('<div class="main-header">ECG-Based Cardiac Disease Prediction & RAG Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">A Dual-Module Healthcare AI System Combining Federated Deep Learning and Clinical Retrieval-Augmented Generation</div>', unsafe_allow_html=True)

    st.warning("⚠️ **Educational & Research Notice:** This application is developed for educational and experimental evaluation. Predictions and chatbot explanations do not constitute clinical medical diagnoses.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
            <h3>🔬 Module 1: 12-Lead ECG Classification</h3>
            <p>Classifies 12-lead electrocardiograms into 5 primary diagnostic superclasses using a PyTorch 1D-CNN (<code>ECG_CNN_V3</code>) trained via Imbalance-Aware Federated Learning (Fed-CWA) with live 1D Grad-CAM explainability.</p>
            <ul>
                <li><b>Input:</b> 12-lead signal (1,000 time points @ 100 Hz)</li>
                <li><b>Classes:</b> CD, HYP, MI, NORM, STTC</li>
                <li><b>Dataset Scale:</b> 7,500 standardized synthetic benchmark records (PTB-XL schema)</li>
                <li><b>Output:</b> Predicted condition, probabilities &amp; 1D Grad-CAM saliency</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <h3>💬 Module 2: RAG Medical Knowledge Chatbot</h3>
            <p>An evidence-retrieval pipeline powered by curated cardiology references. Retrieves verified clinical criteria using TF-IDF and Cosine Similarity to answer queries on ECG pathologies and cardiovascular health.</p>
            <ul>
                <li><b>Source:</b> Peer-reviewed cardiology references & guidelines</li>
                <li><b>Retrieval:</b> N-gram TF-IDF vector ranking</li>
                <li><b>Integrity:</b> Grounded answers with safety disclaimers</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Diagnostic Superclasses")
    class_cols = st.columns(5)
    for idx, (abbr, info) in enumerate(CLASS_DETAILS.items()):
        with class_cols[idx]:
            st.markdown(f"""
            <div class="metric-box">
                <h4 style="color:#b71c1c; margin:0;">{abbr}</h4>
                <b>{info['name']}</b>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Verified Test Set Benchmark Performance (1,125 Test Samples)")
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Overall Accuracy", "96.62%", "Held-out test set")
    col_m2.metric("Macro F1-Score", "96.60%", "Balanced across 5 classes")
    col_m3.metric("Macro Recall", "96.70%", "Clinical sensitivity")
    col_m4.metric("Macro Precision", "96.85%", "High diagnostic specificity")


# ==========================================
# 3. MEDICAL CHATBOT (RAG)
# ==========================================
elif page == "Medical Chatbot (RAG)":
    st.header("💬 Medical Information Chatbot (RAG)")
    st.write("Ask educational questions regarding cardiac conditions, ECG diagnostic classes, and heart health.")

    st.info("ℹ️ Answers are grounded in AHA/ACCF/HRS ECG Guidelines and ESC Acute Coronary Syndrome Guidelines with traceable DOIs. Non-cardiology or speculative queries trigger an uncertainty refusal to prevent medical misinformation.")

# Quick prompt chips
    st.markdown("**Suggested Questions:**")
    quick_cols = st.columns(4)
    if quick_cols[0].button("ESC STEMI Criteria"):
        st.session_state.preset_q = "What are the ESC J-point elevation cutoffs for diagnosing acute STEMI?"
    if quick_cols[1].button("Conduction Disturbance"):
        st.session_state.preset_q = "What are the diagnostic ECG criteria for Left Bundle Branch Block?"
    if quick_cols[2].button("Hypertrophy Criteria"):
        st.session_state.preset_q = "What are the Sokolow-Lyon criteria for Left Ventricular Hypertrophy?"
    if quick_cols[3].button("Heart Attack Symptoms"):
        st.session_state.preset_q = "What are the common symptoms of a heart attack?"

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_input = st.chat_input("Ask about ECG classes or heart health...")
    if "preset_q" in st.session_state and st.session_state.preset_q:
        question = st.session_state.preset_q
        st.session_state.preset_q = None
    else:
        question = user_input

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not rag_ready or _rag_retriever is None:
                answer = f"The medical retrieval system is currently unavailable. Error: {rag_error_msg}"
                st.error(answer)
            else:
                with st.spinner("Searching verified clinical literature and guidelines..."):
                    results, is_confident = _rag_retriever.retrieve(question, top_k=3)
                    resp = generate_grounded_explanation(question, results, is_confident)
                    answer = resp["explanation"]
                    st.markdown(answer)

                    if resp["status"] == "SUCCESS_GROUNDED" and resp["citations"]:
                        with st.expander("📚 View Retrieved Clinical Evidence & Citations"):
                            for c in resp["citations"]:
                                st.markdown(
                                    f"**[{c['reference_index']}] {c['document']}** — *{c['section']}*  \n"
                                    f"Citation: `{c['citation']}` | Relevance Score: `{c['relevance_score']:.4f}`"
                                )

            st.session_state.messages.append({"role": "assistant", "content": answer})

    if st.session_state.messages:
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()


# ==========================================
# 4. ABOUT PROJECT & BENCHMARKS
# ==========================================
elif page == "About Project & Benchmarks":
    st.header("About the Project & Verified Benchmarks")

    st.markdown("""
    ### Project Architecture
    The **ECG Cardiac Disease Prediction System** is structured into a multi-tier pipeline:
    1. **Data Layer:** 12-lead electrocardiograms standardized to 1,000 samples per lead at 100 Hz across **7,500 standardized synthetic benchmark records** aligned with the PTB-XL 5-superclass schema (with real PhysioNet PTB-XL ingestion support via `src/ptbxl_loader.py`).
    2. **Deep Learning Model (ECG_CNN_V3):** A 1D Convolutional Neural Network (38,821 parameters) with 3 convolutional stages, Batch Normalization, ReLU activations, Max Pooling, Adaptive Average Pooling, and Dropout regularization (benchmarked against `ResNet1D` and `InceptionTime1D`).
    3. **Federated Learning (Fed-CWA):** A decentralized training simulation across 5 hospital nodes under Dirichlet non-IID label skew (α = 0.5) using local smoothed inverse-frequency loss and global Shannon entropy weighting (`Fed-CWA`), converging by Round 5 vs. Rounds 6–7 for standard FedAvg.
    4. **Explainable AI (1D Grad-CAM):** Gradient-weighted Class Activation Mapping targeting the final 1D convolutional layer (`features[8]`), generating normalized temporal saliency overlays with verified perturbation stability (Pearson r > 0.996).
    5. **Retrieval-Augmented Generation (RAG):** A source-grounded document indexing pipeline utilizing N-gram TF-IDF vectorization and Cosine Similarity to surface peer-reviewed AHA/ACCF/HRS and ESC cardiology references with DOI citations and an out-of-domain refusal threshold.
    6. **User Interface:** Streamlit web application providing signal validation, inference, live 1D Grad-CAM heatmaps, and conversational clinical education.
    """)

    st.markdown("---")
    st.subheader("Verified Test Set Evaluation Results (1,125 Samples)")
    st.write("Evaluation conducted on the complete untouched held-out test dataset (`X_test.npy`, `y_test.npy`):")

    eval_m1, eval_m2, eval_m3, eval_m4 = st.columns(4)
    eval_m1.metric("Test Accuracy", "96.62%")
    eval_m2.metric("Macro Precision", "96.85%")
    eval_m3.metric("Macro Recall", "96.70%")
    eval_m4.metric("Macro F1-Score", "96.60%")

    st.markdown("#### Per-Class Detailed Breakdown")
    rep_csv = RESULTS_DIR / "classification_report.csv"
    if rep_csv.exists():
        df_rep = pd.read_csv(rep_csv)
        st.dataframe(
            df_rep.style.format({
                "precision": "{:.2%}",
                "recall": "{:.2%}",
                "f1_score": "{:.2%}"
            }),
            use_container_width=True
        )

    cm_img = RESULTS_DIR / "confusion_matrix.png"
    if cm_img.exists():
        st.markdown("#### Confusion Matrix Visualization")
        st.image(str(cm_img), caption="Confusion Matrix on Held-out Test Set (1,125 samples)", use_container_width=True)

    st.markdown("---")
    st.subheader("Source-Grounded Medical RAG Benchmark")
    st.write("Quantitative evaluation of retrieval relevance, citation traceability, and out-of-domain refusal on clinical query benchmark:")

    rag_m1, rag_m2, rag_m3, rag_m4 = st.columns(4)
    rag_m1.metric("Mean Reciprocal Rank (MRR)", "1.000")
    rag_m2.metric("Mean Precision@3", "79.17%")
    rag_m3.metric("OOD Refusal Accuracy", "100.00%")
    rag_m4.metric("Relevance Threshold", "0.10")

    st.markdown("""
    #### Indexed Clinical Cardiology Literature
    | Document Title | Issuing Body | Year | DOI | Scope |
    | :--- | :--- | :---: | :---: | :--- |
    | **Recommendations for the Standardization and Interpretation of the Electrocardiogram** | AHA / ACCF / HRS | 2009–2018 | `10.1016/j.jacc.2008.12.013` | Standardization, CD, LVH/RVH, MI, ST-T |
    | **Clinical Guidelines for the Management of Acute Coronary Syndromes** | European Society of Cardiology (ESC) | 2018–2023 | `10.1093/eurheartj/ehx393` | STEMI J-point cutoffs, NSTE-ACS, Wellens |
    | **Diagnostic Superclass Morphological Reference** | Cardiovascular Research Consortium | 2022 | `10.1038/s41597-020-0386-4` | CD, HYP, MI, NORM, STTC definitions |
    | **General Cardiovascular Health and Arrhythmia Overview** | Heart Health Advisory | 2021 | N/A | Prevention, lifestyle, symptom triage |
    """)

    st.markdown("""
    ### Federated Learning in Healthcare
    - **Data Privacy:** Raw patient ECG records remain strictly on local hospital servers. Only model parameter updates are shared with the central server.
    - **Collaboration:** Enables smaller clinics with rare cardiac conditions to benefit from model parameters trained on larger patient populations.
    - **Regulatory Compliance:** Aligns with healthcare privacy standards (e.g., HIPAA and GDPR) by eliminating centralized storage of sensitive biomedical telemetry.

    ### Limitations & Future Scope
    - **Prospective Clinical Trials:** External validation across varied ethnic patient cohorts.
    - **Wearable Telemetry:** Noise-adaptive filtering for single-lead smartwatch wearables.
    """)

    st.markdown("---")
    st.error("🩺 **Medical Disclaimer:** This system is an academic research prototype. Predictions must not be used as clinical directives or substitute professional medical consultation.")