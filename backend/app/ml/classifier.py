import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ..config import CROPS_DIR, MODELS_DIR
from ..hardware import get_hardware_profile
from .preprocess import preprocess_brightfield

CNN_CLASSES = [
    "target_cell",
    "teardrop_cell",
    "pencil_shape",
    "broken",
    "spikey",
    "damaged",
]
WEIGHTS_PATH = MODELS_DIR / "rbc_multilabel_mobilenetv3.pt"
ONNX_WEIGHTS_PATH = MODELS_DIR / "rbc_multilabel_mobilenetv3.onnx"
LOCAL_META_PATH = MODELS_DIR / "rbc_local_meta.json"
_CNN_MODEL = None
_CNN_ONNX_SESSION = None
_CNN_META: Dict[str, Any] = {}


def save_verified_crop(
    img_bgr: np.ndarray,
    bbox: List[float],
    labels: List[str],
    field_id: int,
    cell_id: int,
) -> Path:
    """Save a 64x64 flat-field + CLAHE cell crop + multi-label JSON matching inference preprocessing 1:1."""
    gray_flat, _ = preprocess_brightfield(img_bgr)
    h, w = gray_flat.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    pad = max(5, int(max(x2 - x1, y2 - y1) * 0.30))
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)

    crop = gray_flat[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = np.zeros((64, 64), dtype=np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    resized = clahe.apply(cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA))

    stem = f"f{field_id}_c{cell_id}"
    img_path = CROPS_DIR / f"{stem}.png"
    meta_path = CROPS_DIR / f"{stem}.json"
    cv2.imwrite(str(img_path), resized)
    meta_path.write_text(json.dumps({"labels": labels, "field_id": field_id, "cell_id": cell_id}), encoding="utf-8")
    return img_path


def get_training_stats() -> Dict[str, Any]:
    """Return verified training crop counts per class and whether the local CNN is active."""
    meta_files = sorted(CROPS_DIR.glob("*.json"))
    class_counts = {c: 0 for c in CNN_CLASSES}
    normal_count = 0
    for mf in meta_files:
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            lbls = set(meta.get("labels", []))
            if "normal" in lbls:
                normal_count += 1
            for c in CNN_CLASSES:
                if c in lbls:
                    class_counts[c] += 1
        except Exception:
            continue

    cnn_active = False
    model_meta = None
    if (WEIGHTS_PATH.exists() or ONNX_WEIGHTS_PATH.exists()) and LOCAL_META_PATH.exists():
        try:
            model_meta = json.loads(LOCAL_META_PATH.read_text(encoding="utf-8"))
            cnn_active = model_meta.get("domain") == "local_brightfield"
        except Exception:
            cnn_active = False

    return {
        "total_verified": len(meta_files),
        "normal_count": normal_count,
        "class_counts": class_counts,
        "cnn_active": cnn_active,
        "model_meta": model_meta,
    }


def _load_cnn_onnx():
    """Load lightweight ONNX MobileNetV3 classifier (~40 MB RAM vs ~350 MB PyTorch)."""
    global _CNN_ONNX_SESSION, _CNN_META
    if _CNN_ONNX_SESSION is not None:
        return _CNN_ONNX_SESSION
    if not ONNX_WEIGHTS_PATH.exists() or not LOCAL_META_PATH.exists():
        return None
    try:
        meta = json.loads(LOCAL_META_PATH.read_text(encoding="utf-8"))
        if meta.get("domain") != "local_brightfield":
            return None
        import onnxruntime as ort

        hw = get_hardware_profile()
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = hw.onnx_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hw.ram_total_gb <= 1.5:
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.enable_mem_pattern = False
        _CNN_ONNX_SESSION = ort.InferenceSession(
            str(ONNX_WEIGHTS_PATH),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        _CNN_META = meta
        return _CNN_ONNX_SESSION
    except Exception:
        return None


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _load_cnn():
    """Only load the local CNN if it was fine-tuned on the user's own unstained brightfield crops."""
    global _CNN_MODEL, _CNN_META
    if _CNN_MODEL is not None:
        return _CNN_MODEL
    if not WEIGHTS_PATH.exists() or not LOCAL_META_PATH.exists():
        return None
    try:
        meta = json.loads(LOCAL_META_PATH.read_text(encoding="utf-8"))
        if meta.get("domain") != "local_brightfield":
            return None
        import timm
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = timm.create_model("mobilenetv3_large_100", pretrained=False, in_chans=1, num_classes=len(CNN_CLASSES))
        state = torch.load(str(WEIGHTS_PATH), map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()
        _CNN_META = meta
        _CNN_MODEL = (model, device)
        return _CNN_MODEL
    except Exception:
        return None


def _calibrate_prob(prob: float, thr: float) -> float:
    """Piecewise-linearly map raw probability so the class's optimal val_threshold aligns to 0.50."""
    thr = max(0.15, min(0.85, float(thr)))
    if prob >= thr:
        return 0.50 + 0.50 * ((prob - thr) / max(1e-4, 1.0 - thr))
    return 0.50 * (prob / max(1e-4, thr))


def predict_crops_cnn(
    gray_flat: np.ndarray,
    cells: List[Dict[str, Any]],
) -> Optional[List[Dict[str, float]]]:
    """Run fast batched MobileNetV3 inference (ONNX on CPU/cloud, FP16 PyTorch on CUDA) with 4x TTA."""
    if not cells:
        return None

    hw = get_hardware_profile()
    use_onnx = (not hw.cuda_available) and ONNX_WEIGHTS_PATH.exists()
    onnx_sess = _load_cnn_onnx() if use_onnx else None
    loaded = None if onnx_sess is not None else _load_cnn()
    if onnx_sess is None and loaded is None:
        return None

    img_size = int(_CNN_META.get("img_size", 64))
    val_thrs = _CNN_META.get("val_thresholds") or {}
    h, w = gray_flat.shape
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    batch_imgs = []
    for c in cells:
        x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
        pad = max(6, int(max(x2 - x1, y2 - y1) * 0.30))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = gray_flat[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = np.zeros((img_size, img_size), dtype=np.uint8)
        resized = (
            clahe.apply(cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)).astype(np.float32)
            / 255.0
        )
        batch_imgs.append(resized)

    batch_sz = hw.cnn_batch_size
    out: List[Dict[str, float]] = []

    if onnx_sess is not None:
        input_name = onnx_sess.get_inputs()[0].name
        arr = np.stack(batch_imgs)[:, None, :, :].astype(np.float32)
        del batch_imgs
        for i in range(0, len(arr), batch_sz):
            xb = np.ascontiguousarray(arr[i : i + batch_sz])
            # 4x Test-Time Augmentation (orig, hflip, vflip, rot90) matching PyTorch 1:1
            p0 = _sigmoid_np(onnx_sess.run(None, {input_name: xb})[0])
            p1 = _sigmoid_np(onnx_sess.run(None, {input_name: np.ascontiguousarray(xb[:, :, :, ::-1])})[0])
            p2 = _sigmoid_np(onnx_sess.run(None, {input_name: np.ascontiguousarray(xb[:, :, ::-1, :])})[0])
            p3 = _sigmoid_np(onnx_sess.run(None, {input_name: np.ascontiguousarray(np.rot90(xb, k=1, axes=(2, 3)))})[0])
            probs = (p0 + p1 + p2 + p3) * 0.25
            for row in probs:
                calibrated = {}
                for j, cls_name in enumerate(CNN_CLASSES):
                    raw_p = float(row[j])
                    thr = val_thrs.get(cls_name)
                    calibrated[cls_name] = _calibrate_prob(raw_p, thr) if thr is not None else raw_p
                out.append(calibrated)
        del arr
        if hw.ram_total_gb <= 1.5:
            gc.collect()
        return out

    import torch

    model, device = loaded
    tensor = torch.from_numpy(np.stack(batch_imgs)[:, None, :, :]).to(device)
    with torch.no_grad():
        for i in range(0, len(tensor), batch_sz):
            xb = tensor[i : i + batch_sz]
            # 4x Test-Time Augmentation (orig, hflip, vflip, rot90) for higher precision
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                p0 = torch.sigmoid(model(xb))
                p1 = torch.sigmoid(model(torch.flip(xb, dims=[3])))
                p2 = torch.sigmoid(model(torch.flip(xb, dims=[2])))
                p3 = torch.sigmoid(model(torch.rot90(xb, k=1, dims=[2, 3])))
                probs = ((p0 + p1 + p2 + p3) * 0.25).float().cpu().numpy()
            for row in probs:
                calibrated = {}
                for j, cls_name in enumerate(CNN_CLASSES):
                    raw_p = float(row[j])
                    thr = val_thrs.get(cls_name)
                    calibrated[cls_name] = _calibrate_prob(raw_p, thr) if thr is not None else raw_p
                out.append(calibrated)
    return out


def reset_local_model() -> Dict[str, Any]:
    """Clear local fine-tuned CNN weights and fall back to clean brightfield physics."""
    global _CNN_MODEL, _CNN_ONNX_SESSION, _CNN_META
    _CNN_MODEL = None
    _CNN_ONNX_SESSION = None
    _CNN_META = {}
    LOCAL_META_PATH.unlink(missing_ok=True)
    WEIGHTS_PATH.unlink(missing_ok=True)
    ONNX_WEIGHTS_PATH.unlink(missing_ok=True)
    return {"status": "reset", "message": "Local AI model reset to clean brightfield physics."}


def finetune_on_verified_crops(epochs: int = 12, lr: float = 1e-3) -> Dict[str, Any]:
    """Fast local RTX GPU fine-tuning on the user's verified crops in data/training_crops/."""
    global _CNN_MODEL
    import timm
    import torch
    import torch.nn as nn

    meta_files = sorted(CROPS_DIR.glob("*.json"))
    if len(meta_files) < 8:
        return {
            "status": "need_more_samples",
            "sample_count": len(meta_files),
            "message": "Verify at least 8 cells in the UI before fine-tuning the local CNN.",
        }

    xs, ys = [], []
    for mf in meta_files:
        ip = mf.with_suffix(".png")
        if not ip.exists():
            continue
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        lbls = set(meta.get("labels", []))
        target = [1.0 if c in lbls else 0.0 for c in CNN_CLASSES]
        xs.append(cv2.resize(img, (64, 64)).astype(np.float32) / 255.0)
        ys.append(target)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model("mobilenetv3_large_100", pretrained=True, in_chans=1, num_classes=len(CNN_CLASSES))
    if WEIGHTS_PATH.exists():
        try:
            model.load_state_dict(torch.load(str(WEIGHTS_PATH), map_location=device, weights_only=True))
        except Exception:
            pass
    model.to(device).train()

    x_t = torch.from_numpy(np.stack(xs)[:, None, :, :]).to(device)
    y_t = torch.from_numpy(np.array(ys, dtype=np.float32)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Class-balanced pos_weight prevents any single over-represented class from hijacking predictions
    y_np = np.array(ys, dtype=np.float32)
    pos_c = np.clip(y_np.sum(axis=0), 1.0, None)
    neg_c = np.clip(len(y_np) - pos_c, 1.0, None)
    pw = torch.tensor(np.clip(neg_c / pos_c, 0.5, 4.0), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    final_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(len(x_t), device=device)
        for i in range(0, len(x_t), 32):
            idx = perm[i : i + 32]
            xb = x_t[idx]
            # Full D4 dihedral augmentation (flips + 90-degree rotations) matching 4x inference TTA
            if torch.rand(1).item() > 0.5:
                xb = torch.flip(xb, dims=[3])
            if torch.rand(1).item() > 0.5:
                xb = torch.flip(xb, dims=[2])
            k_rot = int(torch.randint(0, 4, (1,)).item())
            if k_rot > 0:
                xb = torch.rot90(xb, k=k_rot, dims=[2, 3])
            opt.zero_grad()
            loss = loss_fn(model(xb), y_t[idx])
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

    torch.save(model.state_dict(), str(WEIGHTS_PATH))
    LOCAL_META_PATH.write_text(
        json.dumps({"domain": "local_brightfield", "sample_count": len(xs), "final_loss": round(final_loss, 4)}),
        encoding="utf-8",
    )
    _CNN_MODEL = (model.eval(), device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "status": "trained",
        "device": device,
        "sample_count": len(xs),
        "epochs": epochs,
        "final_loss": round(final_loss, 4),
        "weights_path": str(WEIGHTS_PATH),
    }
