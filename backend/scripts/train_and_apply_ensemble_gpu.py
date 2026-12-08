"""
Train a stronger 2-backbone domain-augmented GPU ensemble (ConvNeXt-Tiny + EfficientNet-B2)
on the permanent clean gold dataset (data/gold_dataset/, zero leakage), benchmark the
3-model ensemble (+ existing MobileNetV3-Large) on the exact same stratified val split,
and relabel MR1, MR2, FR1, FR2 locally on RTX 3050 GPU.

Strict guarantees:
- NEVER repositions grid_roi or cell (cx, cy).
- NEVER adds or removes cells.
- NEVER alters Total RBCs, Normal, or Abnormal Cells counts (verified vs origin/data-sync).
"""
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))
os.environ.pop("GITHUB_TOKEN", None)

from app import database as db
from app.cloud_sync import build_replicate_seed_and_save_local
from app.config import DATA_DIR, MODELS_DIR
from app.ml.classifier import CNN_CLASSES, _calibrate_prob, _load_cnn
from app.ml.preprocess import preprocess_brightfield

# Reuse domain-adaptive morphometry from relabel_robust_gpu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from relabel_robust_gpu import compute_domain_adaptive_morphometry, unsharp_norm_u8

GOLD_DIR = DATA_DIR / "gold_dataset"
IMG_SIZE = 96
TARGET_REPLICATES = ["MR1", "MR2", "FR1", "FR2"]
SIZE_LABELS = {"smaller_than_normal", "size_normal", "larger_than_normal"}

CONVNEXT_PATH = MODELS_DIR / "rbc_ensemble_convnext_tiny.pt"
EFFNET_PATH = MODELS_DIR / "rbc_ensemble_effnet_b2.pt"
ENSEMBLE_META_PATH = MODELS_DIR / "rbc_ensemble_meta.json"


def load_gold_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ws = [], [], []
    for jf in sorted(GOLD_DIR.glob("*.json")):
        ip = jf.with_suffix(".png")
        if not ip.exists():
            continue
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (IMG_SIZE, IMG_SIZE):
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        meta = json.loads(jf.read_text(encoding="utf-8"))
        lset = set(meta.get("labels", []))
        target = [1.0 if cls in lset else 0.0 for cls in CNN_CLASSES]
        xs.append(img)
        ys.append(target)
        ws.append(2.0 if meta.get("is_verified", False) else 1.0)
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(ws, dtype=np.float32)


def stratified_split_indices(y: np.ndarray, val_frac: float = 0.20, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y)
    val_mask = np.zeros(n, dtype=bool)
    order = np.argsort(y.sum(axis=0))
    for j in order:
        pos_idx = np.where((y[:, j] == 1) & (~val_mask))[0]
        target_v = max(2, int(round(y[:, j].sum() * val_frac)))
        already_v = int((y[val_mask, j] == 1).sum())
        need = max(0, target_v - already_v)
        if need > 0 and len(pos_idx) > need:
            chosen = rng.choice(pos_idx, size=need, replace=False)
            val_mask[chosen] = True
    need_total = max(0, int(round(n * val_frac)) - int(val_mask.sum()))
    rem_idx = np.where(~val_mask)[0]
    if need_total > 0 and len(rem_idx) > need_total:
        val_mask[rng.choice(rem_idx, size=need_total, replace=False)] = True
    return np.where(~val_mask)[0], np.where(val_mask)[0]


class DomainAugDataset(Dataset):
    """Brightfield dataset with optics domain augmentation (soft-focus, low-contrast, gamma, noise, 360 rot)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, w: np.ndarray, augment: bool = False):
        self.x = x
        self.y = y
        self.w = w
        self.augment = augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img = self.x[idx].astype(np.float32) / 255.0
        if self.augment:
            angle = float(np.random.uniform(0, 360))
            scale = float(np.random.uniform(0.86, 1.14))
            M = cv2.getRotationMatrix2D((IMG_SIZE / 2.0, IMG_SIZE / 2.0), angle, scale)
            M[0, 2] += float(np.random.uniform(-4.0, 4.0))
            M[1, 2] += float(np.random.uniform(-4.0, 4.0))
            img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT_101)
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
            if np.random.rand() > 0.5:
                img = np.flipud(img).copy()

            # Simulate soft-sepia / low-contrast optics (MR1/MR2 domain!)
            if np.random.rand() < 0.45:
                c_scale = float(np.random.uniform(0.45, 0.90))
                mean_v = float(img.mean())
                img = np.clip((img - mean_v) * c_scale + mean_v + np.random.uniform(-0.08, 0.08), 0.0, 1.0)
            else:
                alpha = float(np.random.uniform(0.82, 1.22))
                beta = float(np.random.uniform(-0.08, 0.08))
                img = np.clip(img * alpha + beta, 0.0, 1.0)

            # Random gamma
            if np.random.rand() < 0.35:
                gamma = float(np.random.uniform(0.75, 1.35))
                img = np.clip(np.power(np.clip(img, 1e-4, 1.0), gamma), 0.0, 1.0)

            # Soft-focus blur (simulates MR1/MR2 defocus & low-zoom Field 7)
            if np.random.rand() < 0.45:
                k = int(np.random.choice([3, 5]))
                sig = float(np.random.uniform(0.4, 1.4))
                img = cv2.GaussianBlur(img, (k, k), sig)

            # Mild sensor noise
            if np.random.rand() < 0.30:
                img = np.clip(img + np.random.normal(0.0, 0.025, img.shape).astype(np.float32), 0.0, 1.0)

        return (
            torch.from_numpy(img[None, :, :]),
            torch.from_numpy(self.y[idx]),
            torch.tensor(self.w[idx], dtype=torch.float32),
        )


def predict_8x_tta_tensor(model: nn.Module, x_u8: np.ndarray, device: str, batch_size: int = 96) -> np.ndarray:
    model.eval()
    probs_chunks = []
    with torch.no_grad():
        for i in range(0, len(x_u8), batch_size):
            xb = torch.from_numpy((x_u8[i : i + batch_size].astype(np.float32) / 255.0)[:, None, :, :]).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                acc = torch.zeros((len(xb), len(CNN_CLASSES)), device=device, dtype=torch.float32)
                for k_rot in range(4):
                    xr = torch.rot90(xb, k=k_rot, dims=[2, 3]) if k_rot else xb
                    acc += torch.sigmoid(model(xr)).float()
                    acc += torch.sigmoid(model(torch.flip(xr, dims=[3]))).float()
                probs_chunks.append((acc / 8.0).cpu().numpy())
    return np.concatenate(probs_chunks, axis=0)


def sweep_f1(probs: np.ndarray, y_val: np.ndarray) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    f1s, thrs = {}, {}
    for j, cname in enumerate(CNN_CLASSES):
        gt = y_val[:, j]
        best_f1, best_t = -1.0, 0.50
        for thr in np.linspace(0.24, 0.78, 28):
            pred = (probs[:, j] >= thr).astype(np.float32)
            tp = float(((pred == 1) & (gt == 1)).sum())
            fp = float(((pred == 1) & (gt == 0)).sum())
            fn = float(((pred == 0) & (gt == 1)).sum())
            f1 = (2 * tp) / max(1.0, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1, best_t = f1, float(thr)
        f1s[cname] = round(best_f1, 3)
        thrs[cname] = round(best_t, 3)
    return round(float(np.mean(list(f1s.values()))), 4), f1s, thrs


def build_tv_backbone(arch: str, num_classes: int) -> nn.Module:
    """Build pretrained torchvision backbone adapted to 1-channel grayscale (fast PyTorch CDN, no HF hang)."""
    if arch == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        old_conv = m.features[0][0]
        new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=(old_conv.bias is not None))
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        m.features[0][0] = new_conv
        m.classifier[2] = nn.Sequential(nn.Dropout(0.25), nn.Linear(m.classifier[2].in_features, num_classes))
        return m
    elif arch == "efficientnet_b2":
        m = tvm.efficientnet_b2(weights=tvm.EfficientNet_B2_Weights.DEFAULT)
        old_conv = m.features[0][0]
        new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=False)
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        m.features[0][0] = new_conv
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(arch)


def train_backbone(
    arch: str,
    save_path: Path,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: str,
    epochs: int = 24,
    lr: float = 3e-4,
    batch_size: int = 64,
) -> Tuple[nn.Module, np.ndarray, float]:
    t0 = time.perf_counter()
    print(f"\n--- Training {arch} ({epochs} epochs, lr={lr}, batch={batch_size}) on {device} ---", flush=True)
    pos_c = np.clip(y_tr.sum(axis=0), 1.0, None)
    neg_c = np.clip(len(y_tr) - pos_c, 1.0, None)
    pos_weight = torch.tensor(np.clip(neg_c / pos_c, 1.0, 5.5), dtype=torch.float32, device=device)

    model = build_tv_backbone(arch, len(CNN_CLASSES))
    model.to(device)

    dl = DataLoader(DomainAugDataset(x_tr, y_tr, w_tr, augment=True), batch_size=batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_f1 = -1.0
    best_state = None
    best_probs = None

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb, wb in dl:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            # Light MixUp (25% of batches) for better calibration & generalization
            if np.random.rand() < 0.25 and len(xb) > 2:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(len(xb), device=device)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                yb = lam * yb + (1.0 - lam) * yb[perm]
                wb = lam * wb + (1.0 - lam) * wb[perm]
            yb_smooth = yb * 0.96 + 0.02
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(xb)
                loss = (loss_fn(logits, yb_smooth).mean(dim=1) * wb).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        if ep in (15, 25, 32, epochs) or ep % 6 == 0:
            val_p = predict_8x_tta_tensor(model, x_val, device)
            mf1, per_c, _ = sweep_f1(val_p, y_val)
            if mf1 > best_f1:
                best_f1 = mf1
                best_probs = val_p
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  ep {ep:2d}/{epochs}: NEW BEST macro_f1={mf1:.4f} {per_c}")

    model.load_state_dict(best_state)
    torch.save(best_state, str(save_path))
    print(f"Saved {arch} -> {save_path.name} (best_f1={best_f1:.4f}, {time.perf_counter()-t0:.1f}s)")
    return model.eval(), best_probs, best_f1


def predict_ensemble_on_field(
    models_weighted: List[Tuple[nn.Module, float]],
    ens_thrs: Dict[str, float],
    gray_flat: np.ndarray,
    cells: List[Dict[str, Any]],
    device: str,
) -> Tuple[List[Dict[str, float]], float]:
    h, w = gray_flat.shape[:2]
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    va_list, vb_list, dyn_ranges = [], [], []
    for c in cells:
        x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
        pad = max(6, int(max(x2 - x1, y2 - y1) * 0.30))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = gray_flat[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        dyn_ranges.append(float(np.percentile(crop, 95) - np.percentile(crop, 5)))
        va = clahe.apply(cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
        vb = clahe.apply(cv2.resize(unsharp_norm_u8(crop), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
        va_list.append(va)
        vb_list.append(vb)

    med_dyn = float(np.median(dyn_ranges)) if dyn_ranges else 70.0
    w_b = 0.55 if med_dyn < 65.0 else 0.25
    w_a = 1.0 - w_b

    arr_a = np.stack(va_list)
    arr_b = np.stack(vb_list)

    tot_probs = np.zeros((len(cells), len(CNN_CLASSES)), dtype=np.float32)
    w_sum = sum(mw for _, mw in models_weighted)
    for mdl, mw in models_weighted:
        pa = predict_8x_tta_tensor(mdl, arr_a, device)
        pb = predict_8x_tta_tensor(mdl, arr_b, device)
        tot_probs += (mw / w_sum) * (w_a * pa + w_b * pb)

    out: List[Dict[str, float]] = []
    for row in tot_probs:
        cal = {}
        for j, cname in enumerate(CNN_CLASSES):
            cal[cname] = _calibrate_prob(float(row[j]), ens_thrs[cname])
        out.append(cal)
    return out, med_dyn


def relabel_all_replicates(models_weighted: List[Tuple[nn.Module, float]], ens_thrs: Dict[str, float], device: str) -> None:
    for rep_name in TARGET_REPLICATES:
        rep = db.get_replicate_by_name(rep_name)
        fields = db.list_fields(rep["id"])
        orig_raw = subprocess.check_output(["git", "show", f"origin/data-sync:saved_datasets/{rep_name}/seed.json"])
        orig_seed = json.loads(orig_raw.decode("utf-8"))
        # Wait: origin/data-sync now has our previous push! Use the commit BEFORE our push (b3cf57b) for original user labels!
        orig_raw = subprocess.check_output(["git", "show", f"b3cf57b:saved_datasets/{rep_name}/seed.json"])
        orig_seed = json.loads(orig_raw.decode("utf-8"))
        orig_by_name = {f["name"]: f for f in orig_seed["fields"]}

        valid_meds = [f["median_diameter_px"] for f in fields if f.get("median_diameter_px") and f["total_rbcs"] >= 5]
        rep_med = float(np.median(valid_meds)) if valid_meds else 24.0
        rep_tot = Counter()
        print(f"\n==================== {rep_name} (3-Model GPU Ensemble) ====================")

        for f in fields:
            cells = db.list_cells(f["id"])
            orig_f = orig_by_name[f["name"]]
            orig_cells = orig_f["cells"]
            assert len(cells) == len(orig_cells)

            if f["id"] == 78:
                updated_cells = []
                for c, oc in zip(cells, orig_cells):
                    lbls = list(oc["labels"])
                    if not any(s in lbls for s in SIZE_LABELS):
                        lbls.append("size_normal")
                    updated_cells.append({
                        "cx": oc["cx"], "cy": oc["cy"], "bbox": c["bbox"], "polygon": c["polygon"],
                        "area_px": c["area_px"], "equiv_diameter_px": c["equiv_diameter_px"],
                        "labels": lbls, "scores": c["scores"], "metrics": c["metrics"],
                        "is_verified": oc.get("is_verified", False), "in_roi": oc.get("in_roi", True),
                    })
                f_upd = db.save_field_analysis(
                    field_id=f["id"], cells=updated_cells,
                    median_diameter_px=f.get("median_diameter_px"),
                    analysis_time_ms=int(f.get("analysis_time_ms") or 0),
                    model_used=f.get("model_used") or "cellpose_sam_v2_gpu + mobilenetv3",
                    fov=orig_f.get("fov"), grid_roi=orig_f.get("grid_roi"),
                )
            else:
                t0 = time.perf_counter()
                img_bgr = cv2.imread(f["file_path"])
                gray_flat, _ = preprocess_brightfield(img_bgr)
                in_roi_diams = [c["equiv_diameter_px"] for c in cells if c["in_roi"]]
                use_med = float(np.median(in_roi_diams)) if len(in_roi_diams) >= 5 else rep_med

                ens_probs, med_dyn = predict_ensemble_on_field(models_weighted, ens_thrs, gray_flat, cells, device)
                is_soft_optics = med_dyn < 65.0

                updated_cells = []
                for c, oc, ep in zip(cells, orig_cells, ens_probs):
                    orig_lbls = list(oc["labels"])
                    orig_set = set(orig_lbls)
                    is_user_abn = any(l in db.ABNORMAL_TRAIT_IDS for l in orig_set)

                    morph_scores, metrics = compute_domain_adaptive_morphometry(c, gray_flat, use_med)

                    fused: Dict[str, float] = {}
                    for k in CNN_CLASSES:
                        ms = morph_scores[k]
                        cs = float(ep[k])
                        if k == "pencil_shape":
                            fused[k] = round(max(0.50 * ms + 0.50 * cs, 0.85 * ms), 3)
                        elif k == "target_cell":
                            if is_soft_optics and ms < 0.25 and cs < 0.82:
                                fused[k] = round(0.55 * ms + 0.45 * cs, 3)
                            else:
                                fused[k] = round(0.30 * ms + 0.70 * cs, 3)
                        elif k in ("spikey", "damaged", "broken"):
                            blend = 0.38 * ms + 0.62 * cs if is_soft_optics else 0.28 * ms + 0.72 * cs
                            fused[k] = round(max(blend, 0.88 * ms, 0.86 * cs), 3)
                        else:  # teardrop_cell
                            blend = 0.35 * ms + 0.65 * cs
                            fused[k] = round(max(blend, 0.82 * ms, 0.85 * cs), 3)

                    merged = list(orig_lbls)
                    if is_user_abn:
                        if not any(s in orig_set for s in SIZE_LABELS):
                            sr = float(c["equiv_diameter_px"]) / max(1.0, use_med)
                            if sr < 0.82:
                                merged.append("smaller_than_normal")
                            elif sr > 1.18:
                                merged.append("larger_than_normal")
                            else:
                                merged.append("size_normal")
                        THRS = {
                            "target_cell": 0.52,
                            "teardrop_cell": 0.48,
                            "pencil_shape": 0.46,
                            "broken": 0.50,
                            "spikey": 0.47,
                            "damaged": 0.48,
                        }
                        for k, thr in THRS.items():
                            if fused[k] >= thr and k not in merged:
                                merged.append(k)
                    else:
                        if not any(s in orig_set for s in SIZE_LABELS):
                            merged.append("size_normal")

                    updated_cells.append({
                        "cx": float(oc["cx"]), "cy": float(oc["cy"]),
                        "bbox": c["bbox"], "polygon": c["polygon"],
                        "area_px": c["area_px"], "equiv_diameter_px": c["equiv_diameter_px"],
                        "labels": merged, "scores": fused, "metrics": metrics,
                        "is_verified": bool(oc.get("is_verified", True)),
                        "in_roi": bool(oc.get("in_roi", True)),
                    })

                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                f_upd = db.save_field_analysis(
                    field_id=f["id"], cells=updated_cells,
                    median_diameter_px=round(use_med, 2),
                    analysis_time_ms=elapsed_ms,
                    model_used="cellpose_sam_v2 + 3model_gpu_ensemble",
                    fov=orig_f.get("fov"), grid_roi=orig_f.get("grid_roi"),
                )
                del img_bgr, gray_flat
                gc.collect()

            orig_in_roi = [c for c in orig_cells if c.get("in_roi", True)]
            orig_counts = db.compute_counts_from_cells(orig_in_roi)
            assert f_upd["grid_roi"] == orig_f["grid_roi"]
            assert f_upd["total_rbcs"] == len(orig_in_roi)
            assert f_upd["counts"]["normal"] == orig_counts["normal"]
            assert f_upd["counts"]["abnormal_cells"] == orig_counts["abnormal_cells"]

            ct = f_upd["counts"]
            for k, v in ct.items():
                rep_tot[k] += int(v)
            rep_tot["total_rbcs"] += int(f_upd["total_rbcs"])
            print(
                f"  [{f_upd['name']:9s}] tot={f_upd['total_rbcs']:3d} (N={ct['normal']:2d},A={ct['abnormal_cells']:3d}) | "
                f"Shape(T={ct['target_cell']:2d},TD={ct['teardrop_cell']:2d},P={ct['pencil_shape']:2d}) | "
                f"Size(S={ct['smaller_than_normal']:2d},N={ct['size_normal']:3d},L={ct['larger_than_normal']:2d}) | "
                f"Memb(B={ct['broken']:2d},Sp={ct['spikey']:2d},D={ct['damaged']:2d})"
            )

        rep_fresh = db.get_replicate(rep["id"])
        fields_fresh = db.list_fields(rep["id"])
        cells_by_field = {ff["id"]: db.list_cells(ff["id"]) for ff in fields_fresh}
        build_replicate_seed_and_save_local(rep_fresh, fields_fresh, cells_by_field)
        print(
            f"  >> {rep_name} TOTAL: {rep_tot['total_rbcs']} (Norm={rep_tot['normal']}, Abn={rep_tot['abnormal_cells']}) | "
            f"Shape(T={rep_tot['target_cell']}, TD={rep_tot['teardrop_cell']}, P={rep_tot['pencil_shape']}) | "
            f"Size(S={rep_tot['smaller_than_normal']}, N={rep_tot['size_normal']}, L={rep_tot['larger_than_normal']}) | "
            f"Memb(B={rep_tot['broken']}, Sp={rep_tot['spikey']}, D={rep_tot['damaged']})"
        )


def main() -> None:
    t_all = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_all, y_all, w_all = load_gold_dataset()
    tr_idx, val_idx = stratified_split_indices(y_all, val_frac=0.20, seed=42)
    print(f"Loaded gold_dataset: {len(x_all)} crops (train={len(tr_idx)}, val={len(val_idx)}) on {device}")

    # 1. Benchmark existing MobileNetV3 on val split
    mb_model, _ = _load_cnn()
    mb_val_probs = predict_8x_tta_tensor(mb_model, x_all[val_idx], device)
    mb_f1, mb_per_c, _ = sweep_f1(mb_val_probs, y_all[val_idx])
    print(f"Baseline MobileNetV3-Large (8x TTA): val_macro_f1={mb_f1:.4f} {mb_per_c}")

    # 2. Train ConvNeXt-Tiny with domain augmentation
    cn_model, cn_val_probs, cn_f1 = train_backbone(
        "convnext_tiny", CONVNEXT_PATH,
        x_all[tr_idx], y_all[tr_idx], w_all[tr_idx], x_all[val_idx], y_all[val_idx],
        device=device, epochs=24, lr=2.5e-4, batch_size=64,
    )

    # 3. Train EfficientNet-B2 with domain augmentation
    ef_model, ef_val_probs, ef_f1 = train_backbone(
        "efficientnet_b2", EFFNET_PATH,
        x_all[tr_idx], y_all[tr_idx], w_all[tr_idx], x_all[val_idx], y_all[val_idx],
        device=device, epochs=26, lr=4e-4, batch_size=64,
    )

    # 4. Evaluate 3-Model Ensemble on val split
    ens_val_probs = 0.45 * cn_val_probs + 0.35 * ef_val_probs + 0.20 * mb_val_probs
    ens_f1, ens_per_c, ens_thrs = sweep_f1(ens_val_probs, y_all[val_idx])
    print(f"\n=== 3-MODEL GPU ENSEMBLE (ConvNeXt-Tiny 0.45 + EffNet-B2 0.35 + MobileNetV3 0.20) ===")
    print(f"  val_macro_f1 = {ens_f1:.4f} (vs baseline {mb_f1:.4f}, delta={ens_f1 - mb_f1:+.4f})")
    print(f"  per_class_f1 = {ens_per_c}")
    print(f"  val_thresholds = {ens_thrs}")

    ENSEMBLE_META_PATH.write_text(
        json.dumps({
            "models": ["convnext_tiny", "tf_efficientnet_b2.ns_jft_in1k", "mobilenetv3_large_100"],
            "weights": [0.45, 0.35, 0.20],
            "baseline_f1": mb_f1,
            "convnext_f1": cn_f1,
            "effnet_f1": ef_f1,
            "ensemble_macro_f1": ens_f1,
            "ensemble_per_class_f1": ens_per_c,
            "val_thresholds": ens_thrs,
        }, indent=2),
        encoding="utf-8",
    )

    # 5. Relabel MR1, MR2, FR1, FR2 with the 3-Model GPU Ensemble
    models_weighted = [(cn_model, 0.45), (ef_model, 0.35), (mb_model, 0.20)]
    relabel_all_replicates(models_weighted, ens_thrs, device)

    # 6. Render visual audit sheet v3
    from relabel_robust_gpu import render_audit_sheet
    render_audit_sheet()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\nALL ENSEMBLE TRAINING + RELABELING COMPLETE in {time.perf_counter() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
