# AI Safety Inspector

Real-time detection of Personal Protective Equipment (PPE) violations on construction and industrial sites. The system detects whether each worker wears a helmet and a safety vest, tracks workers across frames, and reports violations through an interactive Streamlit dashboard.

## Features
- **4-class PPE detection** with YOLO11s: `complete_vest_helmet`, `no_helmet`, `no_vest`, `no_vest_no_helmet`
- **Live camera mode** (WebRTC) and **video upload mode**
- **Multi-person tracking**: each worker gets a persistent ID, so violations are counted once per person, not once per frame
- **Temporal alert logic**: an alert fires only after sustained violations, which reduces false alarms
- **Privacy mode**: optional blur of the background and compliant workers
- **Statistics dashboard**: tracked people, violators, violation types
- **Robust class-name matching**: works with models whose class names are spelled differently (`No Helmet`, `no-vest`, ...)
- **Automated tests** (pytest) covering the core logic and UI

## Tech Stack
Python · PyTorch · Ultralytics YOLO11 · OpenCV · Streamlit · streamlit-webrtc · Roboflow · pytest

## Dataset
Roboflow *Helmet & Vest Detection* (v10), exported in YOLOv11 format.

## Results
| Metric | Value |
|---|---|
| Precision | _fill_ |
| Recall | _fill_ |
| mAP50 | _fill_ |
| mAP50-95 | _fill_ |

## Getting Started
```bash
git clone https://github.com/<username>/ai-safety-inspector.git
cd ai-safety-inspector
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
Put your trained weights at `models/best.pt`, then run:
```bash
python -m streamlit run app.py
```

## Training
Open `nti-1.ipynb` and run the cells in order. It trains on GPU, evaluates on the test split, and copies the best weights to `models/best.pt`.
For NVIDIA GPU support, install the CUDA build of PyTorch (see the notebook).

## Project Structure
```
app.py                    # Streamlit entry point
ai_safety_inspector/      # detector, video processing, tracking stats, UI
models/                   # trained weights (best.pt)
tests/                    # pytest suite
nti-1.ipynb               # training notebook
```

## Limitations
Performance depends on lighting, camera angle, and distance. Fine-tune on footage from the target site for best results.
