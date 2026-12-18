"""
Liver Tumor Segmentation and Detection - Streamlit demo

Model : U-Net with a ResNet34 encoder (segmentation_models_pytorch)
Input : 3 adjacent CT slices (2.5D), 384 x 384, soft-tissue window (-100 to 400 HU)
Output: per-pixel mask (0 = background, 1 = liver, 2 = tumor) and tumor bounding boxes

Run:
    streamlit run app.py --server.maxUploadSize 1024

This is a research prototype for educational purposes. It is NOT a medical device.
"""

import json
import os
import tempfile
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from scipy import ndimage

st.set_page_config(
    page_title="Liver Tumor Segmentation and Detection",
    page_icon="🩻",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Constants (must match the training pipeline)
# ----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
IMG_SIZE = 384
HU_MIN, HU_MAX = -100, 400
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

LIVER_COLOR = np.array([0, 200, 170], dtype=np.float32)   # teal
TUMOR_COLOR = np.array([255, 215, 0], dtype=np.float32)   # yellow
BOX_COLOR = (255, 0, 0)                                    # red

CHECKPOINT_NAMES = [
    "unet_resnet34_checkpoint.pth",
    "best_unet_v2_weights.pth",
]


# ----------------------------------------------------------------------------
# Helpers: files and model
# ----------------------------------------------------------------------------
def find_file(names):
    """Look for a file next to app.py, or inside results/ and models/."""
    if isinstance(names, str):
        names = [names]
    for folder in (APP_DIR, APP_DIR / "results", APP_DIR / "models"):
        for name in names:
            path = folder / name
            if path.is_file():
                return path
    return None


def resolve_weights(user_text):
    if user_text.strip():
        path = Path(user_text.strip()).expanduser()
        if not path.is_absolute():
            path = APP_DIR / path
        return path if path.is_file() else None
    return find_file(CHECKPOINT_NAMES)


@st.cache_resource(show_spinner="Loading model...")
def load_model(weights_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=3)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device


# ----------------------------------------------------------------------------
# Helpers: preprocessing and inference
# ----------------------------------------------------------------------------
def load_nifti(uploaded_file):
    """Read an uploaded .nii / .nii.gz file into a float32 array (H, W, D)."""
    suffix = ".nii.gz" if uploaded_file.name.lower().endswith(".gz") else ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name
    try:
        volume = nib.load(tmp_path).get_fdata(dtype=np.float32)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return volume


def window_ct(volume):
    """Clip to the liver window and scale to uint8 (same as training)."""
    x = np.clip(volume, HU_MIN, HU_MAX)
    x = (x - HU_MIN) / (HU_MAX - HU_MIN)
    return (x * 255).astype(np.uint8)


def make_input(win_vol, index):
    """Build a 3-channel (previous, current, next) slice stack, shape (3, 384, 384)."""
    depth = win_vol.shape[2]
    channels = []
    for k in (index - 1, index, index + 1):
        k = min(max(k, 0), depth - 1)
        s = np.ascontiguousarray(win_vol[:, :, k].T)
        channels.append(cv2.resize(s, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
    return np.stack(channels)


@torch.no_grad()
def predict_batch(model, device, batch_u8):
    """batch_u8: (N, 3, H, W) uint8 -> (N, H, W) uint8 class map."""
    x = batch_u8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    tensor = torch.from_numpy(x).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        logits = model(tensor)
    return logits.float().argmax(1).cpu().numpy().astype(np.uint8)


def analyze_volume(model, device, win_vol):
    depth = win_vol.shape[2]
    preds = np.zeros((depth, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    batch_size = 8 if device.type == "cuda" else 4
    bar = st.progress(0.0, text="Running inference...")
    for start in range(0, depth, batch_size):
        idx = list(range(start, min(start + batch_size, depth)))
        batch = np.stack([make_input(win_vol, i) for i in idx])
        preds[idx] = predict_batch(model, device, batch)
        done = min(start + batch_size, depth)
        bar.progress(done / depth, text=f"Running inference... {done}/{depth} slices")
    bar.empty()
    return preds


# ----------------------------------------------------------------------------
# Helpers: detection and rendering
# ----------------------------------------------------------------------------
def get_boxes(mask, min_area):
    """Connected components of the tumor class -> list of bounding boxes."""
    labeled, _ = ndimage.label(mask == 2)
    boxes = []
    for label_id, sl in enumerate(ndimage.find_objects(labeled), start=1):
        if sl is None:
            continue
        area = int((labeled[sl] == label_id).sum())
        if area < min_area:
            continue
        boxes.append(
            {
                "x0": int(sl[1].start),
                "y0": int(sl[0].start),
                "x1": int(sl[1].stop),
                "y1": int(sl[0].stop),
                "area_px": area,
            }
        )
    return boxes


def render_overlay(ct_u8, pred, boxes, alpha, show_liver, show_tumor, show_boxes):
    base = cv2.cvtColor(ct_u8, cv2.COLOR_GRAY2RGB).astype(np.float32)
    out = base.copy()
    if show_liver:
        m = pred == 1
        out[m] = (1 - alpha) * base[m] + alpha * LIVER_COLOR
    if show_tumor:
        m = pred == 2
        out[m] = (1 - alpha) * base[m] + alpha * TUMOR_COLOR
    out = np.clip(out, 0, 255).astype(np.uint8)
    if show_boxes:
        for b in boxes:
            cv2.rectangle(out, (b["x0"], b["y0"]), (b["x1"] - 1, b["y1"] - 1), BOX_COLOR, 2)
    # Arrays are stored with the origin at the bottom, so flip for an upright view.
    return np.ascontiguousarray(np.flipud(out))


def to_png_bytes(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes() if ok else b""


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.header("Settings")
weights_text = st.sidebar.text_input(
    "Model checkpoint path (optional)",
    value="",
    placeholder="Auto-detect next to app.py",
)
input_mode = st.sidebar.radio(
    "Input type",
    ["CT volume (.nii / .nii.gz)", "Single image slice (PNG / JPG)"],
)
st.sidebar.subheader("Detection")
min_area = st.sidebar.slider(
    "Minimum tumor area (pixels)",
    min_value=5, max_value=200, value=22, step=1,
    help="Predicted tumor regions smaller than this are ignored as noise. "
         "The value 22 was used for the reported test results.",
)
st.sidebar.subheader("Display")
alpha = st.sidebar.slider("Overlay opacity", 0.1, 0.9, 0.45, 0.05)
show_liver = st.sidebar.checkbox("Show liver mask", value=True)
show_tumor = st.sidebar.checkbox("Show tumor mask", value=True)
show_boxes = st.sidebar.checkbox("Show tumor bounding boxes", value=True)


# ----------------------------------------------------------------------------
# Result view (shared by both input modes)
# ----------------------------------------------------------------------------
def show_result(ct_u8, pred, tag):
    boxes = get_boxes(pred, min_area)
    liver_px = int((pred == 1).sum())
    tumor_px = int((pred == 2).sum())
    liver_region = liver_px + tumor_px
    share = (tumor_px / liver_region * 100) if liver_region > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Liver pixels", f"{liver_px:,}")
    c2.metric("Tumor pixels", f"{tumor_px:,}")
    c3.metric("Tumor candidates (boxes)", len(boxes))
    c4.metric("Tumor share of liver region", f"{share:.1f}%")

    overlay = render_overlay(ct_u8, pred, boxes, alpha, show_liver, show_tumor, show_boxes)
    left, right = st.columns(2)
    left.image(np.ascontiguousarray(np.flipud(ct_u8)), caption="Input CT slice",
               use_container_width=True, clamp=True)
    right.image(overlay, caption="Prediction (teal = liver, yellow = tumor, red box = detected tumor)",
                use_container_width=True)

    if boxes:
        with st.expander(f"Detected tumor boxes ({len(boxes)})", expanded=False):
            st.dataframe(pd.DataFrame(boxes), use_container_width=True)
    else:
        st.caption("No tumor candidates detected on this slice with the current settings.")

    report = {
        "image": tag,
        "model_input_size": IMG_SIZE,
        "coordinate_system": "pixels in the 384x384 model input, origin at the bottom-left of the upright view",
        "min_area_px": min_area,
        "liver_pixels": liver_px,
        "tumor_pixels": tumor_px,
        "tumor_boxes": boxes,
    }
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Download overlay (PNG)", to_png_bytes(overlay),
                       file_name=f"{tag}_overlay.png", mime="image/png")
    d2.download_button("Download detections (JSON)", json.dumps(report, indent=2),
                       file_name=f"{tag}_detections.json", mime="application/json")


def jump_to_slice(index):
    st.session_state.slice_idx = int(index)


# ----------------------------------------------------------------------------
# Model performance tab
# ----------------------------------------------------------------------------
def render_performance():
    st.subheader("Test-set performance")
    metrics_path = find_file("test_metrics.json")
    if metrics_path is not None:
        metrics = json.loads(metrics_path.read_text())
        seg = pd.DataFrame(metrics.get("segmentation", {})).T
        seg = seg.rename(columns={"dice": "Dice", "iou": "IoU",
                                  "precision": "Precision", "recall": "Recall"})
        st.markdown("**Segmentation (pixel level)**")
        st.dataframe(seg.round(3), use_container_width=True)

        det = metrics.get("detection", {})
        if det:
            st.markdown("**Tumor detection (lesion level, 2D slices)**")
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Precision", f"{det.get('precision', 0):.3f}")
            d2.metric("Recall", f"{det.get('recall', 0):.3f}")
            d3.metric("F1 score", f"{det.get('f1', 0):.3f}")
            d4.metric("Tumor slices found", det.get("tumor_slices_found", "-"))
            d5.metric("False-alarm slices", det.get("false_alarm_slices", "-"))
            st.caption(f"A predicted box counts as correct when IoU >= {det.get('iou_threshold', 0.3)} "
                       "with a ground-truth box.")
    else:
        st.info("test_metrics.json was not found next to app.py.")

    cols = st.columns(2)
    for col, (fname, caption) in zip(
        cols,
        [("training_curves.png", "Training and validation curves"),
         ("confusion_matrix.png", "Confusion matrix on the test set")],
    ):
        path = find_file(fname)
        if path is not None:
            col.image(str(path), caption=caption, use_container_width=True)

    sample_dir = APP_DIR / "prediction_images"
    samples = sorted(sample_dir.glob("*.png"))[:6] if sample_dir.is_dir() else []
    if samples:
        with st.expander("Sample test predictions"):
            for path in samples:
                st.image(str(path), use_container_width=True)

    st.warning(
        "Limitations: trained on 51 CT volumes (35 train / 7 validation / 9 test patients), "
        "evaluated slice by slice in 2D on slices that contain liver. Small tumors are still "
        "missed more often than large ones."
    )


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("Liver Tumor Segmentation and Detection")
st.caption(
    "U-Net (ResNet34 encoder) trained on the LiTS17 dataset. "
    "Research prototype for educational use only. Not a medical device and not for clinical decisions."
)

tab_infer, tab_perf = st.tabs(["Inference", "Model performance"])

with tab_perf:
    render_performance()

with tab_infer:
    weights_path = resolve_weights(weights_text)
    if weights_path is None:
        st.error(
            "Model checkpoint not found. Place `unet_resnet34_checkpoint.pth` "
            "(or `best_unet_v2_weights.pth`) in the same folder as app.py, "
            "or enter its path in the sidebar."
        )
        st.stop()

    model, device = load_model(str(weights_path))
    st.sidebar.caption(f"Model file: {weights_path.name}")
    st.sidebar.caption(f"Device: {device.type.upper()}")
    if device.type == "cpu":
        st.sidebar.caption("Running on CPU: analysing a full volume can take several minutes.")

    # ------------------------------------------------------------------ volume
    if input_mode.startswith("CT volume"):
        uploaded = st.file_uploader(
            "Upload a CT volume (NIfTI)", type=["nii", "gz"],
            help="Use a LiTS-style volume such as volume-0.nii. For large files start the app with "
                 "--server.maxUploadSize 1024.",
        )
        if uploaded is None:
            st.info("Upload a CT volume to start. Any `volume-*.nii` file from the LiTS dataset works.")
            st.stop()

        volume_id = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.get("vol_id") != volume_id:
            with st.spinner("Reading and windowing the volume..."):
                try:
                    volume = load_nifti(uploaded)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not read this file as a NIfTI volume: {exc}")
                    st.stop()
            if volume.ndim != 3:
                st.error(f"Expected a 3D volume, but the file has {volume.ndim} dimensions.")
                st.stop()
            hu_ok = bool(volume.min() < -200 or volume.max() > 300)
            st.session_state.update(
                vol_id=volume_id,
                win_vol=window_ct(volume),
                preds=None,
                slice_idx=volume.shape[2] // 2,
                hu_ok=hu_ok,
            )
            del volume

        win_vol = st.session_state.win_vol
        height, width, depth = win_vol.shape
        st.success(f"Loaded {uploaded.name}: {height} x {width} x {depth} (slices = {depth})")
        if not st.session_state.get("hu_ok", True):
            st.warning("The intensity range does not look like Hounsfield units. "
                       "Results may be unreliable.")

        if st.button("Analyze full volume", type="primary",
                     help="Runs the model on every slice and summarizes the tumor findings."):
            st.session_state.preds = analyze_volume(model, device, win_vol)

        preds = st.session_state.get("preds")

        if preds is not None:
            tumor_px = (preds == 2).sum(axis=(1, 2))
            liver_px = (preds == 1).sum(axis=(1, 2))
            n_boxes = np.zeros(depth, dtype=int)
            for i in np.where(tumor_px > 0)[0]:
                n_boxes[i] = len(get_boxes(preds[i], min_area))

            st.subheader("Volume summary")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Slices analysed", depth)
            s2.metric("Slices with tumor candidates", int((n_boxes > 0).sum()))
            s3.metric("Total tumor boxes", int(n_boxes.sum()))
            region = int(liver_px.sum() + tumor_px.sum())
            s4.metric("Tumor share of liver region",
                      f"{(tumor_px.sum() / region * 100) if region else 0.0:.1f}%")

            chart = pd.DataFrame({"tumor_pixels": tumor_px}, index=pd.Index(np.arange(depth), name="slice"))
            st.bar_chart(chart, height=180)

            if tumor_px.max() > 0:
                st.button("Jump to the slice with the largest tumor area",
                          on_click=jump_to_slice, args=(int(tumor_px.argmax()),))

        st.subheader("Slice viewer")
        if depth > 1:
            st.slider("Slice index (0-based)", 0, depth - 1, key="slice_idx")
        else:
            st.session_state.slice_idx = 0
        index = int(st.session_state.slice_idx)

        model_input = make_input(win_vol, index)
        if preds is not None:
            prediction = preds[index]
        else:
            prediction = predict_batch(model, device, model_input[None])[0]

        show_result(model_input[1], prediction, f"{Path(uploaded.name).stem}_slice{index}")

    # ------------------------------------------------------------------- image
    else:
        st.caption(
            "Single-image mode repeats the slice in all three channels, so the model gets no "
            "neighbouring-slice context. Accuracy is lower than in volume mode. "
            "Use a soft-tissue window (about -100 to 400 HU) for best results."
        )
        uploaded = st.file_uploader("Upload a CT slice image", type=["png", "jpg", "jpeg"])
        upright = st.checkbox("The image is in the standard upright view (spine at the bottom)", value=True)
        if uploaded is None:
            st.info("Upload a PNG or JPG slice to start. The images in `prediction_images/` are good examples.")
            st.stop()

        data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
        gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            st.error("Could not decode this image.")
            st.stop()
        if upright:
            gray = np.flipud(gray)  # the model was trained with the origin at the bottom
        gray = cv2.resize(np.ascontiguousarray(gray), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        model_input = np.stack([gray, gray, gray])
        prediction = predict_batch(model, device, model_input[None])[0]
        show_result(gray, prediction, Path(uploaded.name).stem)