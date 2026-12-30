# AI Safety Inspector

Real-time PPE compliance monitoring: detects workers who are missing a **helmet** and/or **safety vest** using a
fine-tuned **YOLO11s** model with **ByteTrack** tracking. Two modes: **Live Camera** (laptop webcam, inside the
browser) and **Upload Video** (analyse, play and download an annotated video).

> ⚠️ **The trained weights (`best.pt`) are NOT included in this package.** The original project archive only contained a
> placeholder file. Copy your `best.pt` into the `models/` folder (or set `PPE_MODEL_PATH`) before using
> either mode.

## دليل التشغيل السريع (ويندوز)
1. ثبّت Python 3.10 أو 3.11 أو 3.12 (ليس 3.13) مع تفعيل خيار *Add Python to PATH*.
2. ضع ملف الأوزان `best.pt` داخل المجلد `models\`.
3. انقر مرتين على `setup_and_run.bat` (أول مرة فقط، ينشئ البيئة ويثبّت الحزم ويشغّل التطبيق)، وبعدها استخدم `run.bat`.
4. افتح الرابط الذي يظهر (عادةً http://localhost:8501). للكاميرا: اضغط **Start camera** ووافق على إذن المتصفح.

## Run (Windows, manual)
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Mac/Linux: `./setup_and_run.sh`. The entry point is **`app.py`**. Open http://localhost:8501 (camera access works on
`localhost`; a remote address needs HTTPS).

## Features
| Mode | What it does |
|---|---|
| **Live Camera** | Streams your webcam through the browser (streamlit-webrtc), runs YOLO + ByteTrack on frames, draws boxes/labels, shows live statistics (people, violations, helmet/vest status, tracked IDs, FPS, inference ms). Start/Stop buttons; the camera is released when you press Stop or leave the page. |
| **Upload Video** | MP4 / AVI / MOV / MKV. Original sampling mode (a burst of frames every N seconds) or *Analyse every frame*. Optional privacy blur. Annotated video playback, download, statistics and per-worker table. |

**Model classes** (one box = one worker): `complete_vest_helmet` (compliant), `no_helmet`, `no_vest`,
`no_vest_no_helmet` (violations). Statistics are computed only from these detections; nothing is estimated.

## Settings
Sidebar: weights path, confidence threshold. Live: analyse every N-th frame, processing width (also the model
input size, max 640), privacy blur mode. Upload: every-frame mode, test interval, frames per burst (min 3), blur mode
and strength.
Weights are searched in: sidebar path → `PPE_MODEL_PATH` env var → `models/best.pt` → newest `best.pt` under `runs/`.

### Security and environment variables
| Variable | Effect |
|---|---|
| `PPE_MODEL_PATH` | Full path of the weights file (the only way to load weights from outside the project folder). |
| `PPE_TRUSTED_SHA256` | Comma-separated SHA-256 hashes. When set, any other weights file is refused. |
| `PPE_ALLOW_WEIGHT_UPLOAD=1` | Shows the "upload weights" control in the sidebar (hidden by default). |
| `ULTRALYTICS_SAFE_LOAD` | Set to `1` by the app (weights_only loading). Set `0` only for a file you trust that fails to load. |

The server listens on `localhost` only (`.streamlit/config.toml`). Get the hash of your weights with
`python -c "from ai_safety_inspector.detector import sha256_of; print(sha256_of('models/best.pt'))"`.

## Project structure
```
app.py                       # Streamlit entry point (navigation + layout)
ai_safety_inspector/
  config.py                  # class names, colours, model discovery
  detector.py                # YOLO loading, tracking wrapper, Detection objects
  stats.py                   # thread-safe statistics
  render.py                  # boxes, labels, privacy blur
  video.py                   # video pipeline, temp files, single-pass H.264 encode
  live.py                    # webcam frame processor (streamlit-webrtc)
  jobs.py                    # background video job (survives Streamlit reruns, can be cancelled)
  trackers/                  # ByteTrack config for sampling mode
  ui/                        # theme, components, sidebar, pages
tests/                       # pytest suite (fake model, no weights needed)
models/                      # put best.pt here
nti-1.ipynb                  # training notebook (Roboflow key now read from ROBOFLOW_API_KEY)
.streamlit/config.toml       # dark theme, localhost only, 500 MB upload limit
```

## Tests
```bat
pip install -r requirements-dev.txt
python -m pytest -q tests
```
The suite uses a fake YOLO model, so it checks the pipeline, tracking logic, statistics, video writing and the UI
without needing weights. It does **not** measure detection accuracy.

## Troubleshooting
| Problem | Fix |
|---|---|
| "Model weights missing" | Copy `best.pt` into `models\` (or set `PPE_MODEL_PATH`). |
| "Weights must be inside the project folder" | Move the file into `models\`, or set `PPE_MODEL_PATH` to its full path. |
| "references types outside the supported Ultralytics checkpoint format" | Safe loading refused the file. If you trained it yourself, start the app with `set ULTRALYTICS_SAFE_LOAD=0`. |
| `pip install` fails on torch | Use Python 3.10–3.12 (64-bit). Upgrade pip: `python -m pip install --upgrade pip`. |
| Camera does not start | Allow camera in the browser (lock icon → Camera → Allow); close Teams/Zoom/Camera app; use Chrome or Edge on `http://localhost:8501`; check Windows *Settings → Privacy → Camera* allows desktop apps. |
| Live view is slow | Raise "Analyse every N-th frame", lower "Processing width", close other heavy apps. CPU-only PyTorch is used by default. |
| Video will not play in the page | The H.264 re-encode failed; download the file and open it in VLC. |
| Upload larger than 1 GB | Raise `maxUploadSize` in `.streamlit/config.toml`. |
| Port already used | `streamlit run app.py --server.port 8502` |

## Notes & known limits
* In sampling mode the tracker sees only short bursts, so IDs can change between bursts and "unique" counts can be
  over-counted. Use *Analyse every frame* for exact tracking. Bursts have at least 3 frames, and a separate tracker
  config (`ai_safety_inspector/trackers/bytetrack_sampled.yaml`) keeps lost tracks for ~2 bursts only.
* Every browser session gets its own model instance per mode, because ByteTrack stores its state inside the model.
* The tracker receives boxes from confidence 0.1 (ByteTrack's low-score stage); the confidence slider only filters
  what is drawn and counted.
* A worker counts as a violator only after 2 s of violation score (`VIOLATION_CONFIRM_S` in `config.py`), so a
  single misclassified frame does not change the totals.
* Privacy blur: frames that are not analysed are blurred completely; blur strength scales with the frame size.
* Only load `.pt` files you trust (PyTorch weights can execute code when loaded).
* **Security:** the original notebook contained a Roboflow API key. It was removed, but it was exposed in the old
  archive: revoke/rotate it in your Roboflow account.

## Training details (from the original project, not re-measured here)
YOLO11s · 50 epochs · batch 16 · 640 px · AdamW, lr0 0.00125 (the original notebook did not pass the optimizer, so
Ultralytics' `optimizer=auto` chose AdamW with lr0 = 0.00125 and ignored lr0 = 0.01; the notebook now sets both
explicitly). Dataset: Roboflow *helmet-vest-detection* v10 (352/100/48 images).
Reported test metrics: precision 0.805, recall 0.810, mAP@0.50 0.891, mAP@0.50-0.95 0.650.

## Team
[Mohamed Mahmoud Salem](https://www.linkedin.com/in/mohamed-mahmoud-mohamed-salem) ·
[Ahmed Ayman](https://www.linkedin.com/in/ahmed-ayman-b1648232b) ·
[Antwan Gamil](https://www.linkedin.com/in/antwan-gamil) ·
[Abdelrahman Gamal Zayed](https://www.linkedin.com/in/abdelrahman-gamal-zayed) ·
[Omar Saber](https://www.linkedin.com/in/omar-saber1)

License: see `LICENSE`.
