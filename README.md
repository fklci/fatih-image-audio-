# Image ↔ Audio (30s Musical Edition — Patch 1)
Fix: robust ADSR that clamps segment lengths to prevent ValueError on short slices.

## Run locally
```bash
pip install -r requirements.txt
streamlit run img-audio-converter-app.py
```

## Deploy on Streamlit Cloud
1. Upload `img-audio-converter-app.py` and `requirements.txt` to a **public** GitHub repo.
2. In Streamlit Cloud: New app → select your repo/branch.
3. Main file: `img-audio-converter-app.py` → Deploy.
