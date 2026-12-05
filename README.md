# Veritas: Media Forensic Suite

A Streamlit app for detecting AI-generated or manipulated media. It checks audio and images/video for deepfake signs and produces explainable results and PDF audit reports.

## Features

- **Forensic Audit Desk**: upload audio (`wav`, `mp3`, `flac`, `mpeg`) and get a verdict
- **Hybrid routing**: first looks for cryptographic Content Credentials (C2PA); if none are found, falls back to AI analysis
- **Audio analysis**: Mel-spectrogram acoustic model plus a Hugging Face audio classifier
- **Visual forensics**: image/video scan with a multi-model ensemble (EfficientNet-B4, ViT-B/16, ResNet) and a physical-heuristic check
- **Explainable AI**: Grad-CAM heatmaps show which regions looked synthetic
- **XGBoost meta-classifier** (`xgboost_meta_classifier.json`) to combine model scores
- **PDF reports** of audit results
- **Threshold simulator** (`threshold_tool/`): an interactive 3D visualizer for tuning decision thresholds

## Tech stack

Python, Streamlit, PyTorch / torchvision / torchaudio, Hugging Face Transformers, librosa, XGBoost, scikit-learn, OpenCV, c2pa-python, ReportLab / fpdf2.

## Getting started

```bash
git clone https://github.com/AvneetSingh11/veritas-forensic-audit.git
cd veritas-forensic-audit
pip install -r requirements.txt
streamlit run app.py
```

Model weights are downloaded on first run, so the first launch needs internet access and may take a while.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI (Mission Control, Audit Desk, Visual Forensics, 3D simulator tabs) |
| `veritas_hybrid_router.py` | C2PA check with AI fallback |
| `veritas_audio_auditor.py` | Audio deepfake detection |
| `veritas_visual_auditor.py` | Image/video deepfake detection |
| `xai_utils.py` | Grad-CAM explainability helpers |
| `veritas_pdf_generator.py` | PDF report generation |
| `threshold_tool/` | Standalone threshold visualizer |
