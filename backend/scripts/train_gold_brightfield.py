"""
Export all in-ROI cells from annotated fields in SQLite into a permanent
gold-standard backup (data/gold_dataset/) and train an upgraded brightfield-specific
MobileNetV3-Large (96x96) multi-label classifier on the local RTX GPU with:
  - Generic-abnormal mask protection (cells labeled only 'abnormal_cells' without
    specific sub-traits never poison sub-trait negatives!)
  - 2x sample weighting for human-verified cells
  - Full 360-deg rotation + flip + exposure + blur augmentation
  - Stratified validation split & per-class optimal F1 threshold calibration
"""

import json
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import DATA_DIR, DB_PATH
from app.ml.classifier import CNN_CLASSES, LOCAL_META_PATH, WEIGHTS_PATH
from app.ml.preprocess import preprocess_brightfield

GOLD_DIR = DATA_DIR / "gold_dataset"
GOLD_DIR.mkdir(parents=True, exist_ok=True)
IMG_SIZE = 96


def export_gold_from_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    fields = conn.execute(
        """
        SELECT f.*, r.name AS replicate_name
        FROM fields f
        JOIN replicates r ON r.id = f.replicate_id
        WHERE f.total_rbcs > 0 AND LOWER(r.name) != 'model test'
        ORDER BY f.id ASC
        """
    ).fetchall()

    xs, ys, weights, metas = [], [], [], []
    skipped_generic_abn = 0
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))

    for f in fields:
        img = cv2.imread(f["file_path"])
        if img is None:
            continue
        gray_flat, _ = preprocess_brightfield(img)
        h, w = gray_flat.shape

        cells = conn.execute(
            "SELECT * FROM cells WHERE field_id = ? AND in_roi = 1 ORDER BY cell_index ASC",
            (f["id"],),
        ).fetchall()

        for c in cells:
            bbox = json.loads(c["bbox_json"])
            labels = json.loads(c["labels_json"])
            lset = set(labels)

            # Critical data hygiene: skip cells marked ONLY 'abnormal_cells' without specific sub-traits
            # (e.g., FR1 coarse abnormal labels) so they NEVER poison the 6 sub-trait negatives!
            has_specific_subtrait = any(cls in lset for cls in CNN_CLASSES)
            if "abnormal_cells" in lset and not has_specific_subtrait:
                skipped_generic_abn += 1
                continue

            x1, y1, x2, y2 = [int(v) for v in bbox]
            pad = max(6, int(max(x2 - x1, y2 - y1) * 0.30))
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
            crop = gray_flat[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            norm = clahe.apply(cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))

            stem = f"gold_f{f['id']}_c{c['cell_index']}"
            cv2.imwrite(str(GOLD_DIR / f"{stem}.png"), norm)
            meta = {
                "field_id": f["id"],
                "replicate_name": f["replicate_name"],
                "field_name": f["name"],
                "cell_index": c["cell_index"],
                "labels": labels,
                "is_verified": bool(c["is_verified"]),
                "equiv_diameter_px": c["equiv_diameter_px"],
                "metrics": json.loads(c["metrics_json"]),
            }
            (GOLD_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            target = [1.0 if cls in lset else 0.0 for cls in CNN_CLASSES]
            xs.append(norm)
            ys.append(target)
            # Human-verified cells get 2.0x loss weight so gold annotations dominate auto-labels
            weights.append(2.0 if c["is_verified"] else 1.0)
            metas.append(meta)

    conn.close()
    print(f"Skipped {skipped_generic_abn} coarse abnormal-only cells (prevents negative poisoning)")
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(weights, dtype=np.float32), metas


class GoldDataset(Dataset):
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
            center = IMG_SIZE / 2.0
            M = cv2.getRotationMatrix2D((center, center), angle, float(np.random.uniform(0.90, 1.10)))
            img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT_101)
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
            if np.random.rand() > 0.5:
                img = np.flipud(img).copy()
            alpha = np.random.uniform(0.84, 1.18)
            beta = np.random.uniform(-0.08, 0.08)
            img = np.clip(img * alpha + beta, 0.0, 1.0)
            if np.random.rand() > 0.78:
                img = cv2.GaussianBlur(img, (3, 3), 0.6)
        return (
            torch.from_numpy(img[None, :, :]),
            torch.from_numpy(self.y[idx]),
            torch.tensor(self.w[idx], dtype=torch.float32),
        )


def eval_f1(model, x_val, y_val, device, sweep_thresholds: bool = False):
    model.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(x_val), 64):
            xb = torch.from_numpy((x_val[i : i + 64].astype(np.float32) / 255.0)[:, None, :, :]).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                p0 = torch.sigmoid(model(xb))
                p1 = torch.sigmoid(model(torch.flip(xb, dims=[3])))
                p2 = torch.sigmoid(model(torch.flip(xb, dims=[2])))
                p3 = torch.sigmoid(model(torch.rot90(xb, k=1, dims=[2, 3])))
                probs_list.append(((p0 + p1 + p2 + p3) * 0.25).float().cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)

    f1s = {}
    best_thrs = {}
    for j, cname in enumerate(CNN_CLASSES):
        gt = y_val[:, j]
        if sweep_thresholds:
            best_c_f1, best_t = -1.0, 0.50
            for thr in np.linspace(0.28, 0.76, 25):
                pred = (probs[:, j] >= thr).astype(np.float32)
                tp = float(((pred == 1) & (gt == 1)).sum())
                fp = float(((pred == 1) & (gt == 0)).sum())
                fn = float(((pred == 0) & (gt == 1)).sum())
                f1 = (2 * tp) / max(1.0, 2 * tp + fp + fn)
                if f1 > best_c_f1:
                    best_c_f1, best_t = f1, float(thr)
            f1s[cname] = round(best_c_f1, 3)
            best_thrs[cname] = round(best_t, 3)
        else:
            pred = (probs[:, j] >= 0.5).astype(np.float32)
            tp = float(((pred == 1) & (gt == 1)).sum())
            fp = float(((pred == 1) & (gt == 0)).sum())
            fn = float(((pred == 0) & (gt == 1)).sum())
            f1s[cname] = round((2 * tp) / max(1.0, 2 * tp + fp + fn), 3)
            best_thrs[cname] = 0.50
    return round(float(np.mean(list(f1s.values()))), 4), f1s, best_thrs


def stratified_split_indices(y: np.ndarray, val_frac: float = 0.20, seed: int = 42):
    """Ensure rare classes (Pencil, Broken) are evenly represented in both train and val."""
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


def main():
    t0 = time.time()
    x_all, y_all, w_all, metas = export_gold_from_db()
    print(f"Backed up {len(x_all)} clean gold-standard RBC crops ({IMG_SIZE}x{IMG_SIZE}) to {GOLD_DIR}")
    for j, cname in enumerate(CNN_CLASSES):
        print(f"  {cname:16s}: {int(y_all[:, j].sum())} positives")

    tr_idx, val_idx = stratified_split_indices(y_all, val_frac=0.20, seed=42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training Brightfield MobileNetV3-Large ({IMG_SIZE}x{IMG_SIZE}) on {device} (train={len(tr_idx)}, val={len(val_idx)})...")

    pos_c = np.clip(y_all[tr_idx].sum(axis=0), 1.0, None)
    neg_c = np.clip(len(tr_idx) - pos_c, 1.0, None)
    pos_weight = torch.tensor(np.clip(neg_c / pos_c, 1.0, 6.0), dtype=torch.float32, device=device)

    model = timm.create_model(
        "mobilenetv3_large_100",
        pretrained=True,
        in_chans=1,
        num_classes=len(CNN_CLASSES),
        drop_rate=0.30,
    )
    model.to(device)

    tr_dl = DataLoader(
        GoldDataset(x_all[tr_idx], y_all[tr_idx], w_all[tr_idx], augment=True),
        batch_size=32,
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-3)
    epochs = 65
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_f1 = -1.0
    best_state = None
    best_per_class = {}

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb, wb in tr_dl:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            yb_smooth = yb * 0.95 + 0.025
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(xb)
                per_sample = loss_fn(logits, yb_smooth).mean(dim=1)
                loss = (per_sample * wb).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()) * len(xb)
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            vf1, f1s, _ = eval_f1(model, x_all[val_idx], y_all[val_idx], device, sweep_thresholds=False)
            print(f"Ep {ep:02d}/{epochs} | loss={tot_loss/len(tr_idx):.4f} | val_macro_F1={vf1:.4f} | {f1s}")
            if vf1 > best_f1:
                best_f1 = vf1
                best_per_class = f1s
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    cal_f1, cal_per_class, cal_thrs = eval_f1(model, x_all[val_idx], y_all[val_idx], device, sweep_thresholds=True)
    print(f"\nCALIBRATED VAL MACRO-F1: {cal_f1:.4f} | per-class={cal_per_class} | thresholds={cal_thrs}")

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(WEIGHTS_PATH))
    LOCAL_META_PATH.write_text(
        json.dumps(
            {
                "domain": "local_brightfield",
                "img_size": IMG_SIZE,
                "sample_count": int(len(x_all)),
                "val_macro_f1": cal_f1,
                "val_per_class_f1": cal_per_class,
                "val_thresholds": cal_thrs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"SAVED GOLD BRIGHTFIELD MODEL -> {WEIGHTS_PATH} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
