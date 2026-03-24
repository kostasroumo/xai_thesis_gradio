---
title: XAI Gradio ZeroGPU App
emoji: mag
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# xai_thesis_gradio

Gradio-based Explainable AI app for image analysis using pretrained `torchvision` ResNet50 and multiple explanation methods:

- Grad-CAM
- Integrated Gradients
- Occlusion
- LIME

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open: `http://127.0.0.1:7860`

## Deploy On Hugging Face Spaces

1. Create a new HF Space (SDK: `Gradio`)
2. Upload/push all files from this folder
3. In Space settings, enable ZeroGPU if available on your plan
4. Launch the app

## Notes

- First run downloads official pretrained ResNet50 weights.
- LIME and Occlusion are naturally slower than Grad-CAM.
- The app uses caching for repeated runs on same image/settings.
