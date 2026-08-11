"""
dashboard.py - Web Interface for MultiModal
"""

import sys
import os
import json
from pathlib import Path

# --- 1. FORCE PATH INJECTION ---
root_dir = Path(__file__).resolve().parent
folders_to_add = [
    str(root_dir),
    str(root_dir / "1.7 evaluation"),
    str(root_dir / "1.4 models")
]
for folder in folders_to_add:
    if folder not in sys.path:
        sys.path.insert(0, folder)

import streamlit as st
import subprocess
import glob
import pandas as pd

try:
    from metrics import plot_roc_curve_and_find_threshold # type: ignore
except ImportError:
    st.error("⚠️ Dashboard cannot find 'metrics.py'. Ensure it exists in '1.5 detection/'.")

# Configure the web page
st.set_page_config(page_title="MultiModal Dashboard", page_icon="🛡️", layout="wide")

# --- CUSTOM CSS INJECTION TO FIX ALL BUTTON STYLING ---
st.markdown("""
    <style>
    /* 1. Target standard secondary buttons (Data Prep, RF Training, etc.) */
    div.stButton > button:first-child {
        border: 1px solid #4B4B4B !important; 
        border-radius: 6px !important;       
        background-color: #1E1E1E !important;
        color: white !important;
        transition: all 0.2s ease-in-out;
    }
    
    div.stButton > button:first-child:hover {
        border-color: #4F8BF9 !important;    
        color: #4F8BF9 !important;           
    }

    /* 2. Target PRIMARY buttons (Run Forensic Audit, Run Live Scan) */
    div.stButton > button[kind="primary"] {
        background-color: #BF3636 !important; 
        border: 1px solid #BF3636 !important;
        color: white !important;
    }
    
    div.stButton > button[kind="primary"]:hover {
        background-color: #E04343 !important; 
        border: 1px solid #E04343 !important;
        color: white !important;
    }

    /* 3. Target Number Input + and - buttons */
    button[data-testid="stNumberInputStepDown"], 
    button[data-testid="stNumberInputStepUp"] {
        border: 1px solid #4B4B4B !important;
        background-color: #1E1E1E !important;
        color: white !important;
        border-radius: 4px !important;
    }
    
    button[data-testid="stNumberInputStepDown"]:hover, 
    button[data-testid="stNumberInputStepUp"]:hover {
        border-color: #4F8BF9 !important;
        color: #4F8BF9 !important;
    }

    /* 4. Target Header Buttons (Deploy & Three Dots) */
    header[data-testid="stHeader"] button {
        border: 1px solid #4B4B4B !important;
        background-color: #1E1E1E !important;
        color: white !important;
        border-radius: 6px !important;
    }
    
    header[data-testid="stHeader"] button:hover {
        border-color: #4F8BF9 !important;
        color: #4F8BF9 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛡️ MultiModal Master Dashboard")
st.markdown("Control the Multimodal Phishing Detection pipeline and monitor real-time progress.")
st.divider()

# --- STATE MANAGEMENT ---
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

# --- UI PLACEHOLDERS ---
log_placeholder = st.empty()
results_placeholder = st.empty()

def run_pipeline_phase(phase_name, sample_idx=None, start_idx=0, force=False, mode="INDISTRIBUTION"):
    """Executes a phase in the specified mode."""
    cmd = [sys.executable, "main.py", "--phase", phase_name]
    if sample_idx is not None: cmd.extend(["--sample", str(sample_idx)])
    if start_idx > 0: cmd.extend(["--start_index", str(start_idx)])
    if force: cmd.append("--force")
        
    env = os.environ.copy()
    env["DATA_MODE"] = mode

    # UTF-8 encoding applied to Tabs 1 & 2 batch processing
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace', bufsize=1, env=env
    )

    with log_placeholder.container():
        st.markdown(f"### ⚙️ Executing Phase: `{phase_name}` ({mode} Mode)")
        log_box = st.empty()
        log_text = ""
        for line in process.stdout:
            log_text += line
            log_box.code(log_text[-3000:], language="bash") 
    
    process.wait()
    if process.returncode == 0:
        log_placeholder.empty() 
        return True
    return False

def check_if_files_exist(phase_name, mode):
    if mode == "EXTERNAL":
        base_dir = "1.11 outputs/external_results"
        if phase_name == "prep": return os.path.exists("1.1 data/processed_external") and len(os.listdir("1.1 data/processed_external")) > 0
        if phase_name == "test": return os.path.exists(f"{base_dir}/final_metrics.csv")
        if phase_name == "audit": return len(glob.glob(f"{base_dir}/explanations/audit_*.txt")) > 0
    else:
        base_dir = "1.11 outputs/in_distribution_results"
        if phase_name == "prep": return os.path.exists("1.1 data/processed") and len(os.listdir("1.1 data/processed")) > 0
        if phase_name == "train-rf": return os.path.exists("1.4 models/rf_model.joblib")
        if phase_name == "train-vllm": return os.path.exists("1.4 models/MultiModal_SmolVLM_LoRA/adapter_config.json")
        if phase_name == "test": return os.path.exists(f"{base_dir}/final_metrics.csv")
        if phase_name == "audit": return len(glob.glob(f"{base_dir}/explanations/audit_*.txt")) > 0
    return False

@st.dialog("⚠️ File Management")
def confirm_action(phase, button_title, sample=None, start_idx=0, mode="INDISTRIBUTION"):
    st.write(f"You are about to run: **{button_title}** in **{mode}** mode.")
    run_btn_text = "Run / Resume" if (phase == "test" and start_idx > 0) else "Overwrite"
    
    col1, col2, col3 = st.columns(3)
    if col1.button(run_btn_text, type="primary", use_container_width=True):
        st.session_state.pending_action = {"phase": phase, "sample": sample, "start_idx": start_idx, "action": "overwrite", "mode": mode}
        st.rerun() 
    if col2.button("Keep Current", use_container_width=True):
        st.session_state.pending_action = {"phase": phase, "sample": sample, "start_idx": start_idx, "action": "keep", "mode": mode}
        st.rerun()
    if col3.button("Cancel", use_container_width=True): st.rerun()

def handle_button_click(phase, title, sample=None, start_idx=0, mode="INDISTRIBUTION"):
    if check_if_files_exist(phase, mode) and not (phase == "test" and start_idx > 0):
        confirm_action(phase, title, sample, start_idx, mode)
    else:
        st.session_state.pending_action = {"phase": phase, "sample": sample, "start_idx": start_idx, "action": "overwrite", "mode": mode}
        st.rerun()

# --- TABBED UI LAYOUT ---
tab1, tab2, tab3 = st.tabs(["🏠 In-Distribution", "🌍 External Validation", "🚀 Live Scanner Demo"])

# ==========================================
# TAB 1: IN-DISTRIBUTION
# ==========================================
with tab1:
    st.subheader("Lab Dataset Execution")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("1. Run Data Prep", key="id_1", use_container_width=True): handle_button_click("prep", "Data Preparation", mode="INDISTRIBUTION")
    with col2:
        if st.button("2. Train Random Forest", key="id_2", use_container_width=True): handle_button_click("train-rf", "RF Training", mode="INDISTRIBUTION")
    with col3:
        if st.button("3. Train VLLM (LoRA)", key="id_3", use_container_width=True): handle_button_click("train-vllm", "VLLM Fine-tuning", mode="INDISTRIBUTION")
    with col4:
        id_eval_start = st.number_input("Resume Index", min_value=0, value=0, key="id_res")
        if st.button("4. Run Evaluation", key="id_4", use_container_width=True): handle_button_click("test", "Evaluation", start_idx=id_eval_start, mode="INDISTRIBUTION")

    st.divider()
    audit_col, tuning_col = st.columns(2)
    with audit_col:
        id_audit_sample = st.number_input("Sample Index", min_value=0, value=0, key="id_aud_num")
        if st.button("5. Run Forensic Audit", type="primary", key="id_5", use_container_width=True):
            handle_button_click("audit", "Forensic Audit", sample=id_audit_sample, mode="INDISTRIBUTION")
    with tuning_col:
        if st.button("6. Calculate Optimal Threshold", key="id_6", use_container_width=True):
            ensemble_path = root_dir / "1.11 outputs" / "in_distribution_results" / "ensemble_training_data.csv"
            roc_path = root_dir / "1.11 outputs" / "in_distribution_results" / "optimized_roc.png"
            if ensemble_path.exists():
                df = pd.read_csv(ensemble_path)
                y_true = df["Ground Truth"].tolist()
                y_scores = df["final_risk_score"].tolist()
                best_tau = plot_roc_curve_and_find_threshold(y_true, y_scores, str(roc_path))
                st.success(f"🎯 Optimal Threshold: {best_tau:.4f}")
                st.image(str(roc_path), use_container_width=True)
            else:
                st.warning("⚠️ ensemble_training_data.csv not found.")

# ==========================================
# TAB 2: EXTERNAL Validation
# ==========================================
with tab2:
    st.subheader("Zero-Day Crawler Execution")
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("1. Process Zero-Day Data", key="ext_1", use_container_width=True): 
            handle_button_click("prep", "External Data Prep", mode="EXTERNAL")
    with col2:
        ext_eval_start = st.number_input("Resume Index", min_value=0, value=0, key="ext_res")
        if st.button("4. Run External Evaluation", type="primary", key="ext_4", use_container_width=True): 
            handle_button_click("test", "External Evaluation", start_idx=ext_eval_start, mode="EXTERNAL")
            
    st.divider()
    ext_audit_sample = st.number_input("Zero-Day Sample Index", min_value=0, value=0, key="ext_aud_num")
    if st.button("5. Run Forensic Audit (Zero-Day)", key="ext_5", use_container_width=False):
        handle_button_click("audit", "External Forensic Audit", sample=ext_audit_sample, mode="EXTERNAL")

# ==========================================
# TAB 3: LIVE SCANNER DEMO 
# ==========================================
with tab3:
    st.subheader("Live MultiModal Phishing Scanner")
    st.markdown("Provide a suspect URL, upload a screenshot, **or both**, to run real-time inference.")
    
    live_url = st.text_input("🔗 Target URL (Optional):", placeholder="https://secure-update-login.com")
    live_img = st.file_uploader("📸 Webpage Screenshot (Optional):", type=["png", "jpg", "jpeg"])
    
    # Auto-disable and uncheck if no image is provided
    image_uploaded = live_img is not None
    generate_heatmap = st.checkbox(
        "🎨 Generate Interpretability Heatmap (Requires high VRAM / may extend compute time)", 
        value=image_uploaded,           
        disabled=not image_uploaded,    
        help="You must upload a screenshot to enable visual heatmap generation." if not image_uploaded else ""
    )

    # 🔥 NEW: Checkbox to disable the timeout
    disable_timeout = st.checkbox(
        "⏳ Disable 90s Timeout (Let heatmap render for as long as it takes)", 
        value=False,
        disabled=not generate_heatmap # Grays out if heatmap generation is already disabled
    )
    
    if st.button("🚀 Run Live Scan", type="primary", use_container_width=True):
        if live_url or live_img:
            temp_img_path = ""
            
            if live_img:
                temp_img_path = str(root_dir / "1.11 outputs" / "temp_live_upload.png")
                with open(temp_img_path, "wb") as f:
                    f.write(live_img.getbuffer())
            
            with st.spinner("Executing MultiModal Inference..."):
                cmd = [sys.executable, "live_inference.py", "--url", live_url, "--image", temp_img_path]
                if not generate_heatmap:
                    cmd.append("--skip_heatmap")
                if disable_timeout:
                    cmd.append("--disable_timeout")
                
                # UTF-8 encoding specifically applied to Tab 3 Live Scan
                process = subprocess.Popen(
                    cmd, 
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.STDOUT, 
                    text=True, 
                    encoding='utf-8', 
                    errors='replace'
                )
                
                progress_bar = st.progress(5, text="🚀 Starting Live Scan... (ETA: Calculating)")
                log_box = st.empty()
                log_text = ""
                
                for line in process.stdout:
                    log_text += line
                    log_box.code(log_text[-1500:], language="bash")
                    
                    if "Loading MultiModal VLLM" in line:
                        progress_bar.progress(20, text="🧠 Loading 2B Model into GPU VRAM... (ETA: ~10 seconds)")
                    elif "Analyzing Visuals and URL" in line:
                        progress_bar.progress(50, text="📝 Running AI Inference... (Normal ETA: ~30s | If RAM Paging: 6-8 mins)")
                    elif "Generating Interpretability Heatmap" in line:
                        progress_bar.progress(85, text="🎨 Rendering Grad-CAM Heatmap... (ETA: ~15 seconds)")
                    elif "Live Scan Complete" in line:
                        progress_bar.progress(100, text="✅ Scan Complete!")
                        
                process.wait()
                
            output_dir = root_dir / "1.11 outputs" / "live_demo"
            report_path = output_dir / "live_report.json"
            heatmap_path = output_dir / "live_heatmap.png"
            
            if report_path.exists():
                with open(report_path, "r", encoding="utf-8") as f:
                    report = json.load(f)
                
                st.write("") 
                if report.get("is_phishing", False):
                    st.error("🚨 FINAL VERDICT: PHISHING DETECTED 🚨", icon="🚫")
                else:
                    st.success("✅ FINAL VERDICT: LEGITIMATE SITE ✅", icon="🛡️")
                st.divider()
                
                # Dynamic layout columns depending on if a heatmap was generated
                if heatmap_path.exists() and report.get('has_image') and generate_heatmap:
                    r_col1, r_col2 = st.columns([1, 1.5])
                else:
                    r_col1 = st.container()
                    r_col2 = None
                
                with r_col1:
                    st.markdown("### 🧠 VLLM Forensic Audit")
                    
                    # Display Timeout Warning if triggered
                    if report.get('heatmap_timeout', False):
                        st.warning("⚠️ **Hardware Timeout:** The Grad-CAM visualizer was aborted to protect your system's memory. The text audit below completed successfully.")
                        
                    st.info(f"**Target URL Evaluated:** {report.get('url', 'N/A')}")
                    st.info(f"**Brand Identified:** {report.get('brand', 'Unknown')}")
                    
                    display_intent = report.get('intent', 'Unknown')
                    if not display_intent: display_intent = "Login Box / Data Entry"
                    st.warning(f"**Attack Intent:** {display_intent}")
                    
                    mismatch = report.get('mismatch', 'Unknown')
                    if "Yes" in mismatch or "yes" in mismatch:
                        st.error(f"**URL Mismatch Detected:** {mismatch}")
                    else:
                        st.success(f"**URL Mismatch Detected:** {mismatch}")
                        
                    st.markdown("#### Raw Output Log")
                    st.code(report.get('raw_output', ''), language="text")
                    
                if r_col2 and heatmap_path.exists():
                    with r_col2:
                        if report.get('heatmap_timeout', False):
                            st.markdown("### 🎨 Visual Analysis Aborted")
                        else:
                            st.markdown("### 🎨 SigLIP Vision Attention Map")
                        st.image(str(heatmap_path), use_container_width=True)
        else:
            st.error("⚠️ Please provide at least one input (URL or Image) to run the scan.")


# --- EXECUTION CATCHER ---
if st.session_state.pending_action:
    action_data = st.session_state.pending_action
    st.session_state.pending_action = None
    if action_data["action"] == "overwrite":
        success = run_pipeline_phase(
            action_data["phase"], 
            action_data["sample"], 
            start_idx=action_data["start_idx"], 
            force=True,
            mode=action_data["mode"]
        )
    else:
        success = True 

    if success:
        with results_placeholder.container():
            base_dir = "1.11 outputs/external_results" if action_data["mode"] == "EXTERNAL" else "1.11 outputs/in_distribution_results"
            viz_dir = f"{base_dir}/visualizations"
            txt_dir = f"{base_dir}/explanations"
            
            if action_data["phase"] == "test":
                st.subheader(f"📊 Evaluation Results ({action_data['mode']})")
                csv_path = f"{base_dir}/final_metrics.csv"
                if os.path.exists(csv_path): st.dataframe(pd.read_csv(csv_path), use_container_width=True)
                cm_path = f"{base_dir}/cm_id_test.png"
                if os.path.exists(cm_path): st.image(cm_path, use_container_width=True)
                
            elif action_data["phase"] == "audit":
                st.subheader(f"🧠 Audit Output ({action_data['mode']})")
                viz_files = glob.glob(f"{viz_dir}/audit_viz_*.png")
                if viz_files: st.image(max(viz_files, key=os.path.getctime), use_container_width=True)
                txt_files = glob.glob(f"{txt_dir}/audit_*.txt")
                if txt_files:
                    with open(max(txt_files, key=os.path.getctime), "r", encoding="utf-8") as f:
                        st.text_area("Audit Report", f.read(), height=300)