"""
Two-Stage Brightfield-Adapted Multi-Label RBC Morphology Trainer on RTX GPU:
  Stage A: Pretrain MobileNetV3-Large on Chula-RBC-12 (~20,000 expert-labeled RBCs)
           converted to CLAHE-normalized grayscale with rotation & brightfield contrast augmentation.
  Stage B: Domain-adapt on the user's real unstained hemocytometer verified crops
           (data/training_crops/) mixed with Chula-RBC-12 replay to prevent forgetting.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import CROPS_DIR
from app.ml.classifier import CNN_CLASSES, WEIGHTS_PATH

# Official Chula-RBC-12 numeric class ID -> our multi-label CNN heads
CHULA_ID_TO_LABELS = {
    0: [],                       # Normal
    1: [],                       # Macrocyte (Size Variation handled geometrically)
    2: [],                       # Microcyte (Size Variation handled geometrically)
    3: [],                       # Spherocyte
    4: ["target_cell"],          # Target cell (codocyte)
    5: ["damaged"],              # Stomatocyte
    6: ["pencil_shape"],         # Ovalocyte / Elliptocyte
    7: ["teardrop_cell"],        # Teardrop (dacryocyte)
    8: ["spikey"],               # Burr cell (echinocyte)
    9: ["broken", "damaged"],    # Schistocyte
    # 10 = Uncategorised (skip), 11 = Hypochromia (skip)
}


def _normalize_crop(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    return clahe.apply(resized)


def load_chula_dataset(data_dir: Path, crop_radius: int = 26) -> Tuple[np.ndarray, np.ndarray]:
    img_dir = data_dir / "Dataset"
    lbl_dir = data_dir / "Label"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Expected Dataset/ and Label/ inside {data_dir}")

    xs: List[np.ndarray] = []
    ys: List[List[float]] = []

    lbl_files = sorted(lbl_dir.glob("*.txt"))
    for lf in lbl_files:
        stem = lf.stem
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            cand = img_dir / f"{stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]

        lines = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                cx = int(round(float(parts[0])))
                cy = int(round(float(parts[1])))
                cls_id = int(float(parts[2]))
            except ValueError:
                continue

            if cls_id not in CHULA_ID_TO_LABELS:
                continue

            x1, y1 = max(0, cx - crop_radius), max(0, cy - crop_radius)
            x2, y2 = min(w, cx + crop_radius), min(h, cy + crop_radius)
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue

            crop = _normalize_crop(img[y1:y2, x1:x2])
            lbls = CHULA_ID_TO_LABELS[cls_id]
            target = [1.0 if c in lbls else 0.0 for c in CNN_CLASSES]
            xs.append(crop)
            ys.append(target)

    return np.stack(xs), np.array(ys, dtype=np.float32)


def load_local_verified_crops() -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[List[float]] = []
    for mf in sorted(CROPS_DIR.glob("*.json")):
        ip = mf.with_suffix(".png")
        if not ip.exists():
            continue
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        lbls = set(meta.get("labels", []))
        target = [1.0 if c in lbls else 0.0 for c in CNN_CLASSES]
        xs.append(_normalize_crop(img))
        ys.append(target)
    if not xs:
        return np.zeros((0, 64, 64), dtype=np.uint8), np.zeros((0, len(CNN_CLASSES)), dtype=np.float32)
    return np.stack(xs), np.array(ys, dtype=np.float32)


class RBCDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, augment: bool = False):
        self.x = x
        self.y = y
        self.augment = augment

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        img = self.x[idx].astype(np.float32) / 255.0
        if self.augment:
            # Rotation-invariant flips + 90-deg turns
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k).copy()
            if np.random.rand() > 0.5:
                img = np.fliplr(img).copy()
            if np.random.rand() > 0.5:
                img = np.flipud(img).copy()
            # Brightfield domain-adaptation jitter (contrast, brightness, occasional soft blur)
            alpha = np.random.uniform(0.78, 1.25)
            beta = np.random.uniform(-0.12, 0.12)
            img = np.clip(img * alpha + beta, 0.0, 1.0)
            if np.random.rand() > 0.70:
                img = cv2.GaussianBlur(img, (3, 3), 0.7)
            if np.random.rand() > 0.70:
                noise = np.random.normal(0, 0.025, img.shape).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0)
        return torch.from_numpy(img[None, :, :]), torch.from_numpy(self.y[idx])


def evaluate(model, loader, device) -> Tuple[float, dict]:
    model.eval()
    all_p, all_y = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            probs = torch.sigmoid(model(xb)).cpu().numpy()
            all_p.append(probs)
            all_y.append(yb.numpy())
    p = np.concatenate(all_p, axis=0)
    y = np.concatenate(all_y, axis=0)
    preds = (p >= 0.5).astype(np.float32)
    f1s = {}
    for j, cname in enumerate(CNN_CLASSES):
        tp = float(((preds[:, j] == 1) & (y[:, j] == 1)).sum())
        fp = float(((preds[:, j] == 1) & (y[:, j] == 0)).sum())
        fn = float(((preds[:, j] == 0) & (y[:, j] == 1)).sum())
        f1 = (2 * tp) / max(1.0, 2 * tp + fp + fn)
        f1s[cname] = round(f1, 3)
    macro_f1 = float(np.mean(list(f1s.values())))
    return round(macro_f1, 4), f1s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--epochs", default=16, type=int)
    parser.add_argument("--finetune-epochs", default=10, type=int)
    parser.add_argument("--batch-size", default=128, type=int)
    args = parser.parse_args()

    t0 = time.time()
    x_all, y_all = load_chula_dataset(args.data_dir)
    print(f"Loaded {len(x_all)} Chula-RBC-12 crops in {time.time()-t0:.1f}s")
    for j, cname in enumerate(CNN_CLASSES):
        print(f"  {cname:16s}: {int(y_all[:, j].sum())} positives")

    # 85/15 train/val split
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(x_all))
    n_val = max(500, int(len(x_all) * 0.15))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_ds = RBCDataset(x_all[tr_idx], y_all[tr_idx], augment=True)
    val_ds = RBCDataset(x_all[val_idx], y_all[val_idx], augment=False)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training MobileNetV3-Large on {device}...")

    # Class-balanced positive weights (clamped [1.5, 12.0] for clean precision/recall balance)
    pos_counts = np.clip(y_all[tr_idx].sum(axis=0), 1.0, None)
    neg_counts = len(tr_idx) - pos_counts
    pos_weight = torch.tensor(np.clip(neg_counts / pos_counts, 1.5, 12.0), dtype=torch.float32, device=device)

    model = timm.create_model("mobilenetv3_large_100", pretrained=True, in_chans=1, num_classes=len(CNN_CLASSES))
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_f1 = -1.0
    best_state = None

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb in tr_dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()) * len(xb)
        sched.step()
        val_f1, f1s = evaluate(model, val_dl, device)
        print(f"[Stage A] Ep {ep:02d}/{args.epochs} | loss={tot_loss/len(tr_ds):.4f} | val_macro_F1={val_f1:.4f} | {f1s}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Stage B: Domain adaptation on user's real unstained hemocytometer crops + Chula replay!
    x_loc, y_loc = load_local_verified_crops()
    if len(x_loc) >= 8:
        print(f"\n[Stage B] Domain-adapting on {len(x_loc)} real hemocytometer crops + Chula replay...")
        # Oversample local crops so brightfield domain represents ~40% of each epoch
        rep_n = max(1, int((len(tr_idx) * 0.15) // len(x_loc)))
        x_rep = np.tile(x_loc, (rep_n, 1, 1))
        y_rep = np.tile(y_loc, (rep_n, 1))
        sub_chula = rng.choice(tr_idx, size=min(len(tr_idx), len(x_rep) * 2), replace=False)

        x_mix = np.concatenate([x_rep, x_all[sub_chula]], axis=0)
        y_mix = np.concatenate([y_rep, y_all[sub_chula]], axis=0)
        mix_dl = DataLoader(RBCDataset(x_mix, y_mix, augment=True), batch_size=64, shuffle=True)

        opt_ft = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
        loss_ft = nn.BCEWithLogitsLoss()
        for ep in range(1, args.finetune_epochs + 1):
            model.train()
            tot_loss = 0.0
            for xb, yb in mix_dl:
                xb, yb = xb.to(device), yb.to(device)
                opt_ft.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    loss = loss_ft(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(opt_ft)
                scaler.update()
                tot_loss += float(loss.item()) * len(xb)
            val_f1, f1s = evaluate(model, val_dl, device)
            print(f"[Stage B] Ep {ep:02d}/{args.finetune_epochs} | loss={tot_loss/len(x_mix):.4f} | val_macro_F1={val_f1:.4f}")

    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(WEIGHTS_PATH))
    print(f"\nSAVED TRAINED WEIGHTS -> {WEIGHTS_PATH} (total time: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
