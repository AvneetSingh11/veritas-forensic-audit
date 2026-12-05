# Veritas: Media Forensic Suite

Veritas is a Streamlit app for checking whether audio, images or video were made or edited with AI. It gives you a verdict, shows why it reached it, and can save the result as a PDF report.

## How it works

For a file you upload, the app first looks for C2PA Content Credentials, which are cryptographic records of where a file came from. If it finds none, it falls back to the AI models.

- **Audio:** converts the clip to a Mel spectrogram and runs it through an acoustic model and a Hugging Face audio classifier. Accepts wav, mp3, flac and mpeg.
- **Images and video:** runs several vision models (EfficientNet-B4, ViT-B/16 and a ResNet) together with a physical-heuristic check.
- **Explanations:** Grad-CAM heatmaps mark the regions that looked synthetic.
- **Combining scores:** an XGBoost model (`xgboost_meta_classifier.json`) blends the individual scores.
- **Reports:** audit results can be exported as a PDF.

There is also a small standalone tool in `threshold_tool/` with a 3D view for playing with decision thresholds.

## Running it

```bash
git clone https://github.com/AvneetSingh11/veritas-forensic-audit.git
cd veritas-forensic-audit
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the model weights, so it needs an internet connection and can take a while.

## Files

- `app.py` is the Streamlit interface
- `veritas_hybrid_router.py` does the C2PA check and the fallback
- `veritas_audio_auditor.py` handles audio detection
- `veritas_visual_auditor.py` handles image and video detection
- `xai_utils.py` has the Grad-CAM helpers
- `veritas_pdf_generator.py` builds the PDF reports
- `threshold_tool/` is the threshold visualizer
