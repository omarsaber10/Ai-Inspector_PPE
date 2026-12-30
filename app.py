"""
AI Safety Inspector - PPE Detection (YOLO11s)
تشغيل:  streamlit run app.py
"""
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Safety Inspector",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
MODEL_CANDIDATES = [
    os.environ.get("PPE_MODEL", ""),
    r"E:\NINU\ppe_runs\ppe_yolo11s_v2\weights\best.pt",
    str(Path.home() / "ppe_runs" / "ppe_yolo11s_v2" / "weights" / "best.pt"),
    str(Path(__file__).parent / "best.pt"),
]
ALERT_DIR = Path(os.environ.get("PPE_ALERTS_DIR", Path(__file__).parent / "alerts"))

UNSAFE = {"no_helmet", "no_vest", "no_vest_no_helmet"}
# BGR colors (OpenCV)
CLASS_COLORS = {
    "complete_vest_helmet": (80, 200, 60),
    "no_helmet": (0, 140, 255),
    "no_vest": (0, 215, 255),
    "no_vest_no_helmet": (40, 40, 235),
}
CLASS_LABELS = {
    "complete_vest_helmet": "Helmet + Vest ✅",
    "no_helmet": "No Helmet",
    "no_vest": "No Vest",
    "no_vest_no_helmet": "No Helmet & No Vest",
}

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px;}
.hero {
    background: linear-gradient(120deg, #0f2027 0%, #203a43 45%, #2c5364 100%);
    border-radius: 22px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem;
    color: #fff; position: relative; overflow: hidden;
    box-shadow: 0 12px 32px rgba(0,0,0,.25);
}
.hero:after {
    content: "🦺"; position: absolute; right: 2rem; top: 50%;
    transform: translateY(-50%); font-size: 7rem; opacity: .18;
}
.hero h1 {margin: 0 0 .3rem 0; font-size: 2.3rem; font-weight: 800; color: #fff;}
.hero p {margin: 0; font-size: 1.05rem; color: #d7e6ee; max-width: 760px;}
.badges {margin-top: 1rem; display: flex; gap: .5rem; flex-wrap: wrap;}
.badge {
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
    padding: .25rem .8rem; border-radius: 999px; font-size: .82rem; color: #fff;
}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .8rem; margin: .4rem 0 1rem 0;}
.card {
    background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.22);
    border-radius: 16px; padding: .9rem 1.1rem;
}
.card .v {font-size: 1.9rem; font-weight: 800; line-height: 1.1;}
.card .l {font-size: .78rem; opacity: .7; text-transform: uppercase; letter-spacing: .06em;}
.card.good .v {color: #2ecc71;}
.card.bad .v {color: #ff4b4b;}
.status {
    border-radius: 14px; padding: .9rem 1.2rem; font-weight: 700; font-size: 1.05rem;
    margin-bottom: .8rem; text-align: center;
}
.status.ok {background: rgba(46,204,113,.16); border: 1px solid #2ecc71; color: #2ecc71;}
.status.bad {background: rgba(255,75,75,.16); border: 1px solid #ff4b4b; color: #ff4b4b; animation: pulse 1s infinite;}
.status.idle {background: rgba(128,128,128,.12); border: 1px solid rgba(128,128,128,.3);}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(255,75,75,.5);} 70%{box-shadow:0 0 0 14px rgba(255,75,75,0);} 100%{box-shadow:0 0 0 0 rgba(255,75,75,0);}}
.legend {display: flex; align-items: center; gap: .6rem; margin: .35rem 0;}
.dot {width: 14px; height: 14px; border-radius: 50%; display: inline-block;}
.stTabs [data-baseweb="tab-list"] {gap: .5rem;}
.stTabs [data-baseweb="tab"] {
    border-radius: 12px 12px 0 0; padding: .6rem 1.2rem; font-weight: 600;
}
div.stButton > button[kind="primary"] {border-radius: 12px; font-weight: 700; padding: .55rem 1.4rem;}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Model + device
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    from ultralytics import YOLO  # lazy import

    return YOLO(path)


@st.cache_resource
def get_device():
    try:
        import torch

        if torch.cuda.is_available():
            return "0", torch.cuda.get_device_name(0), True
    except Exception:
        pass
    return "cpu", "CPU", False


def default_model_path() -> str:
    for c in MODEL_CANDIDATES:
        if c and Path(c).exists():
            return c
    return MODEL_CANDIDATES[1]


# ----------------------------------------------------------------------------
# Detection helpers
# ----------------------------------------------------------------------------
class Stats:
    def __init__(self):
        self.frames = 0
        self.violation_frames = 0
        self.counts = Counter()
        self.score = 0
        self.alerts = 0

    @property
    def compliance(self) -> float:
        if self.frames == 0:
            return 100.0
        return 100.0 * (1 - self.violation_frames / self.frames)


def infer(model, frame, opts):
    return model.predict(
        frame,
        conf=opts["conf"],
        imgsz=opts["imgsz"],
        device=opts["device"],
        half=opts["half"],
        verbose=False,
    )[0]


def draw(frame, res, names, blur_bg):
    h, w = frame.shape[:2]
    dets = []
    for b in res.boxes:
        name = names[int(b.cls[0])]
        conf = float(b.conf[0])
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        dets.append((name, conf, (x1, y1, x2, y2)))

    unsafe = any(n in UNSAFE for n, _, _ in dets)
    out = frame.copy()
    if unsafe and blur_bg:
        out = cv2.GaussianBlur(out, (21, 21), 0)
        for _, _, (x1, y1, x2, y2) in dets:
            out[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

    for name, conf, (x1, y1, x2, y2) in dets:
        color = CLASS_COLORS.get(name, (0, 0, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        label = f"{CLASS_LABELS.get(name, name).replace(' ✅', '')} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ytop = max(y1 - th - 10, 0)
        cv2.rectangle(out, (x1, ytop), (x1 + tw + 8, ytop + th + 10), color, -1)
        cv2.putText(out, label, (x1 + 4, ytop + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out, dets, unsafe


def save_alert(frame) -> Path:
    ALERT_DIR.mkdir(parents=True, exist_ok=True)
    path = ALERT_DIR / f"alert_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    cv2.imwrite(str(path), frame)
    return path


def update_stats(stats: Stats, dets, unsafe, threshold, annotated, alert_list):
    stats.frames += 1
    for name, _, _ in dets:
        stats.counts[name] += 1
    if unsafe:
        stats.violation_frames += 1
        stats.score += 1
    else:
        stats.score = max(0, stats.score - 1)
    if stats.score >= threshold:
        alert_list.append(str(save_alert(annotated)))
        stats.alerts += 1
        stats.score = 0


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
def metrics_html(stats: Stats) -> str:
    comp_cls = "good" if stats.compliance >= 90 else "bad"
    viol_cls = "bad" if stats.violation_frames else "good"
    alert_cls = "bad" if stats.alerts else "good"
    return f"""
<div class="grid">
  <div class="card"><div class="v">{stats.frames}</div><div class="l">Frames analyzed</div></div>
  <div class="card {viol_cls}"><div class="v">{stats.violation_frames}</div><div class="l">Violation frames</div></div>
  <div class="card {comp_cls}"><div class="v">{stats.compliance:.0f}%</div><div class="l">Compliance</div></div>
  <div class="card {alert_cls}"><div class="v">{stats.alerts}</div><div class="l">Alerts raised</div></div>
</div>"""


def status_html(unsafe: bool, n_det: int) -> str:
    if n_det == 0:
        return '<div class="status idle">👀 No workers detected</div>'
    if unsafe:
        return '<div class="status bad">🚨 PPE VIOLATION DETECTED</div>'
    return '<div class="status ok">✅ All workers compliant</div>'


def counts_df(stats: Stats) -> pd.DataFrame:
    data = {CLASS_LABELS.get(k, k).replace(" ✅", ""): v for k, v in stats.counts.items()}
    return pd.DataFrame({"Detections": data}) if data else pd.DataFrame({"Detections": {}})


def show_alert_gallery(alerts):
    if not alerts:
        st.caption("No alerts yet.")
        return
    recent = list(reversed(alerts[-6:]))
    cols = st.columns(3)
    for i, p in enumerate(recent):
        if Path(p).exists():
            cols[i % 3].image(p, caption=Path(p).stem.replace("alert_", ""), use_container_width=True)


def to_h264(src: Path):
    """Convert to browser-playable H.264 if ffmpeg exists; else return None."""
    if not shutil.which("ffmpeg"):
        return None
    dst = src.with_name(src.stem + "_h264.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(dst)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return dst
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
device, device_name, has_gpu = get_device()

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    model_path = st.text_input("Model weights (best.pt)", value=default_model_path())
    conf = st.slider("Confidence threshold", 0.10, 0.95, 0.50, 0.05)
    imgsz = st.select_slider("Inference size", options=[320, 480, 640, 800], value=640)
    threshold = st.slider("Alert after N violation frames", 5, 100, 35, 5,
                          help="Each violating frame adds 1 to a score; a clean frame subtracts 1.")
    blur_bg = st.toggle("Blur background on violation", value=True)
    half = st.toggle("FP16 (faster on GPU)", value=has_gpu, disabled=not has_gpu)

    st.divider()
    if has_gpu:
        st.success(f"🟢 GPU: {device_name}")
    else:
        st.warning("🟡 Running on CPU (slow). Check your torch/CUDA install.")
    st.caption("Alerts are saved to:")
    st.code(str(ALERT_DIR), language=None)

opts = {"conf": conf, "imgsz": imgsz, "device": device, "half": half and has_gpu}

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <h1>AI Safety Inspector</h1>
  <p>Real-time construction-site PPE monitoring. Detects missing helmets and safety vests
  from your webcam, uploaded videos, or images - powered by YOLO11.</p>
  <div class="badges">
    <span class="badge">YOLO11s</span><span class="badge">4 classes</span>
    <span class="badge">{'GPU · ' + device_name if has_gpu else 'CPU mode'}</span>
    <span class="badge">Live alerts</span>
  </div>
</div>""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
if not Path(model_path).exists():
    st.error(f"Model file not found: `{model_path}`\n\nPut the path to your trained **best.pt** in the sidebar "
             "(or set the `PPE_MODEL` environment variable).")
    st.stop()

try:
    model = load_model(model_path)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the model: {e}")
    st.stop()
names = model.names

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_home, tab_cam, tab_vid, tab_img = st.tabs(["🏠 Overview", "📷 Live Camera", "🎞️ Video Upload", "🖼️ Image"])

# ---- Overview ---------------------------------------------------------------
with tab_home:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.subheader("How it works")
        st.markdown(
            """
1. **Pick a mode** - live laptop camera, an uploaded video, or a single image.
2. **YOLO11** detects each worker and classifies their PPE status.
3. A **violation score** rises on every unsafe frame and drops on safe ones - so a single flicker
   doesn't trigger a false alarm.
4. When the score reaches your threshold, a **snapshot alert** is saved and shown in the gallery.
"""
        )
        st.subheader("Tips")
        st.markdown(
            "- Lower the **inference size** or enable **FP16** if the video lags.\n"
            "- Raise the **confidence** slider to reduce false positives.\n"
            "- For uploaded videos, **process every Nth frame** to go faster."
        )
    with c2:
        st.subheader("Detection classes")
        for cls_name, bgr in CLASS_COLORS.items():
            rgb = f"rgb({bgr[2]},{bgr[1]},{bgr[0]})"
            tag = "Safe" if cls_name not in UNSAFE else "Violation"
            st.markdown(
                f'<div class="legend"><span class="dot" style="background:{rgb}"></span>'
                f"<b>{CLASS_LABELS[cls_name].replace(' ✅', '')}</b> &nbsp;<span style='opacity:.6'>· {tag}</span></div>",
                unsafe_allow_html=True,
            )
        st.caption(f"Model: `{Path(model_path).name}` · classes loaded: {len(names)}")

# ---- Live camera ------------------------------------------------------------
with tab_cam:
    st.subheader("Live laptop camera")
    st.caption("Runs locally on your machine. Toggle the switch to start; toggle again to stop.")

    if "cam_stats" not in st.session_state:
        st.session_state.cam_stats = Stats()
        st.session_state.cam_alerts = []

    o1, o2, o3, o4 = st.columns([1, 1, 1, 1])
    cam_index = o1.number_input("Camera index", 0, 10, 0, help="0 = built-in webcam")
    mirror = o2.checkbox("Mirror view", value=True)
    run_cam = o3.toggle("▶ Start camera", key="run_cam")
    if o4.button("↺ Reset stats"):
        st.session_state.cam_stats = Stats()
        st.session_state.cam_alerts = []

    left, right = st.columns([2.2, 1])
    frame_ph = left.empty()
    with right:
        status_ph = st.empty()
        metrics_ph = st.empty()
        chart_ph = st.empty()

    stats: Stats = st.session_state.cam_stats
    alerts = st.session_state.cam_alerts
    metrics_ph.markdown(metrics_html(stats), unsafe_allow_html=True)
    status_ph.markdown(status_html(False, 0), unsafe_allow_html=True)

    if run_cam:
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(cam_index), backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            st.error("Cannot open the camera. Close other apps using it, or try another camera index.")
        else:
            try:
                n = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Camera stream ended.")
                        break
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    res = infer(model, frame, opts)
                    annotated, dets, unsafe = draw(frame, res, names, blur_bg)
                    update_stats(stats, dets, unsafe, threshold, annotated, alerts)

                    frame_ph.image(annotated, channels="BGR", use_container_width=True)
                    status_ph.markdown(status_html(unsafe, len(dets)), unsafe_allow_html=True)
                    n += 1
                    if n % 5 == 0:
                        metrics_ph.markdown(metrics_html(stats), unsafe_allow_html=True)
                    if n % 20 == 0:
                        chart_ph.bar_chart(counts_df(stats))
            finally:
                cap.release()

    st.markdown("#### 🚨 Recent alerts")
    show_alert_gallery(alerts)

# ---- Video upload -----------------------------------------------------------
with tab_vid:
    st.subheader("Analyze an uploaded video")
    up = st.file_uploader("Drop a video here", type=["mp4", "avi", "mov", "mkv"], key="vid_up")
    skip = st.slider("Process every Nth frame (higher = faster)", 1, 5, 1, key="vid_skip")

    if up is not None:
        st.video(up)
        if st.button("▶ Analyze video", type="primary"):
            tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
            tmp_in.write(up.getbuffer())
            tmp_in.close()

            cap = cv2.VideoCapture(tmp_in.name)
            if not cap.isOpened():
                st.error("Cannot read this video file.")
            else:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                out_path = Path(tempfile.gettempdir()) / f"ppe_out_{int(time.time())}.mp4"
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

                v_stats, v_alerts = Stats(), []
                left, right = st.columns([2.2, 1])
                frame_ph = left.empty()
                with right:
                    status_ph = st.empty()
                    metrics_ph = st.empty()
                prog = st.progress(0.0, text="Starting...")

                t0, idx, last = time.time(), 0, None
                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if idx % skip == 0 or last is None:
                            res = infer(model, frame, opts)
                            annotated, dets, unsafe = draw(frame, res, names, blur_bg)
                            update_stats(v_stats, dets, unsafe, threshold, annotated, v_alerts)
                            last = (annotated, dets, unsafe)
                        annotated, dets, unsafe = last
                        writer.write(annotated)

                        if idx % 3 == 0:
                            frame_ph.image(annotated, channels="BGR", use_container_width=True)
                            status_ph.markdown(status_html(unsafe, len(dets)), unsafe_allow_html=True)
                            metrics_ph.markdown(metrics_html(v_stats), unsafe_allow_html=True)
                            prog.progress(min(idx / total, 1.0), text=f"Frame {idx}/{total}")
                        idx += 1
                finally:
                    cap.release()
                    writer.release()
                    os.unlink(tmp_in.name)

                prog.progress(1.0, text=f"Done in {time.time() - t0:.1f}s")
                metrics_ph.markdown(metrics_html(v_stats), unsafe_allow_html=True)
                st.success("Analysis complete.")

                r1, r2 = st.columns([1, 1])
                with r1:
                    st.markdown("#### 📊 Detections by class")
                    st.bar_chart(counts_df(v_stats))
                with r2:
                    st.markdown("#### 🚨 Alert snapshots")
                    show_alert_gallery(v_alerts)

                playable = to_h264(out_path)
                final = playable or out_path
                if playable:
                    st.markdown("#### 🎬 Annotated video")
                    st.video(str(playable))
                else:
                    st.info("Install **ffmpeg** to preview the annotated video here. You can still download it below.")
                with open(final, "rb") as f:
                    st.download_button("⬇️ Download annotated video", f.read(),
                                       file_name="ppe_annotated.mp4", mime="video/mp4")

# ---- Image ------------------------------------------------------------------
with tab_img:
    st.subheader("Analyze a single image")
    img_up = st.file_uploader("Drop an image here", type=["jpg", "jpeg", "png", "webp"], key="img_up")
    if img_up is not None:
        arr = np.frombuffer(img_up.getvalue(), np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            st.error("Cannot decode this image.")
        else:
            res = infer(model, frame, opts)
            annotated, dets, unsafe = draw(frame, res, names, blur_bg)
            st.markdown(status_html(unsafe, len(dets)), unsafe_allow_html=True)
            a, b = st.columns(2)
            a.image(frame, channels="BGR", caption="Original", use_container_width=True)
            b.image(annotated, channels="BGR", caption="Detections", use_container_width=True)
            if dets:
                st.dataframe(
                    pd.DataFrame(
                        [{"Class": CLASS_LABELS.get(n, n).replace(" ✅", ""), "Confidence": round(c, 3),
                          "Status": "Violation" if n in UNSAFE else "Safe"} for n, c, _ in dets]
                    ),
                    use_container_width=True, hide_index=True,
                )
