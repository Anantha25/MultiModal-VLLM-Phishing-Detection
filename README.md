# Project MultiModal: VLLM-Based Phishing Detection Dashboard

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B)
![Framework](https://img.shields.io/badge/PyTorch-Transformers-EE4C2C)

## Overview

Project MultiModal is an AI research initiative focused on detecting sophisticated phishing attempts using multimodal learning and cross-modal reasoning.

Traditional phishing detection approaches often rely only on textual analysis. This project leverages **Visual Large Language Models (VLLMs)** such as **SmolVLM** and **LLaVA** to jointly analyze visual and textual information from suspicious content, enabling richer contextual understanding and improved detection capability.

The repository includes:

* Data preprocessing pipelines
* Multimodal inference workflows
* Model training and fine-tuning scripts
* Explainability modules
* Evaluation tools
* Interactive Streamlit dashboard for real-time phishing analysis

---

## Repository Structure

Large datasets and generated outputs are stored externally to keep the GitHub repository lightweight and efficient.

### Local Repository Structure

```text
MultiModal-VLLM-Phishing-Detection/
│
├── 1.2 datasets/          # Dataset configuration and loading scripts
├── 1.3 preprocessing/     # Data extraction and preprocessing
├── 1.4 models/            # VLLM architecture and model utilities
├── 1.5 detection/         # Core phishing detection logic
├── 1.6 training/          # Fine-tuning scripts (LoRA, training configs)
├── 1.7 evaluation/        # Validation metrics and performance evaluation
├── 1.8 explainability/    # Explainability and interpretation modules
├── 1.9 utils/             # Utility/helper functions
│
├── dashboard.py           # Main Streamlit dashboard
├── live_inference.py      # Real-time inference pipeline
├── main.py                # Main backend execution script
├── config.py              # Central configuration file
│
└── requirements.txt
```

---

## External Resources

The following folders are hosted separately due to GitHub file-size limitations.

Download them from the Google Drive repository below:

**Google Drive Repository**

https://drive.google.com/drive/folders/13QxRBkCR9vq_aoGxNENWi-gbh7qCfsHo?usp=sharing

Place the downloaded folders directly into the project root directory:

```text
├── 1.1 data/          # Raw and processed datasets
├── Extra Data/        # Additional datasets and backups
└── 1.10 Outputs/      # Logs, model outputs, generated results
```

> Note: These folders are intentionally excluded through `.gitignore` to prevent accidental uploads.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Anantha25/MultiModal-VLLM-Phishing-Detection.git

cd MultiModal-VLLM-Phishing-Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download external data

Download:

* `1.1 data/`
* `Extra Data/`
* `1.10 Outputs/`

Move these folders into the root project directory.

---

## Usage

Run the Streamlit dashboard locally:

```bash
streamlit run dashboard.py
```

The dashboard will launch in your default web browser and enable:

* Real-time phishing analysis
* Multimodal inference
* Visual and textual input processing
* Explainable prediction outputs

---

## Research Context

This project was developed as part of a **Master of Artificial Intelligence** research program at **Universiti Kebangsaan Malaysia (UKM)**.

Special appreciation is extended to **Dr. Lailatul Qadri Zakaria** for academic supervision, guidance, and support throughout the development and completion of this research.

---

## Future Improvements

Potential future work includes:

* Expansion to larger multimodal benchmark datasets
* Integration of newer VLLM architectures
* Enhanced explainability techniques
* Cloud deployment for scalable inference
* Real-time browser extension implementation

---
## Citation

If you use this work in research, please cite:

```bibtex
@misc{multimodal_phishing_detection,
  title={Project MultiModal: VLLM-Based Phishing Detection Dashboard},
  author={Anantha Sahthiyan},
  year={2026}
}
```
