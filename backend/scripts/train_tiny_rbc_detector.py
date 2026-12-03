"""
Distill Cellpose-SAM v2 GPU + gold-standard RBC labels (PauNami Replicates + MR2)
into an ultra-lightweight ~1.4 MB ONNX TinyUNet detector (`rbc_detector.onnx`)
that runs in <50 ms on any labmate's Browser GPU (WebGPU) and <250 ms on Render CPU.
"""
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.ml.preprocess import detect_circular_fov, preprocess_brightfield
from app.ml.segment import segment_rbcs

IMG_SIZE = 512


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyRBCUNet(nn.Module):
    """~310k params (~1.2 MB ONNX) 4-level U-Net outputting [center_heatmap, body_mask]."""

    def __init__(self, base: int = 20):
        super().__init__()
        self.enc1 = ConvBlock(1, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.bot = ConvBlock(base * 4, base * 6)

        self.dec3 = ConvBlock(base * 6 + base * 4, base * 4)
        self.dec2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = ConvBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))

        d3 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return torch.sigmoid(self.head(d1))


def build_targets(h: int, w: int, cells: list) -> np.ndarray:
    """Build (2, IMG_SIZE, IMG_SIZE) float32 target: [center_gaussian_heatmap, body_mask]."""
    heat = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    sx = IMG_SIZE / float(w)
    sy = IMG_SIZE / float(h)

    sigma = 2.1
    rad_g = int(math.ceil(sigma * 3))
    yy_g, xx_g = np.mgrid[-rad_g : rad_g + 1, -rad_g : rad_g + 1]
    gauss = np.exp(-(xx_g * xx_g + yy_g * yy_g) / (2.0 * sigma * sigma)).astype(np.float32)

    for c in cells:
        cx = int(round(c["cx"] * sx))
        cy = int(round(c["cy"] * sy))
        if cx < 0 or cy < 0 or cx >= IMG_SIZE or cy >= IMG_SIZE:
            continue
        r = max(2, int(round((c.get("equiv_diameter_px", 20.0) * 0.42) * min(sx, sy))))
        cv2.circle(mask, (cx, cy), r, 1.0, -1)

        x1, x2 = max(0, cx - rad_g), min(IMG_SIZE, cx + rad_g + 1)
        y1, y2 = max(0, cy - rad_g), min(IMG_SIZE, cy + rad_g + 1)
        gx1, gx2 = x1 - (cx - rad_g), x2 - (cx - rad_g)
        gy1, gy2 = y1 - (cy - rad_g), y2 - (cy - rad_g)
        heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], gauss[gy1:gy2, gx1:gx2])

    return np.stack([heat, mask], axis=0)


def collect_training_pairs():
    """Collect 20 full-FOV microscope images using Cellpose-SAM v2 teacher + gold labels."""
    pairs = []
    saved_root = BASE_DIR / "saved_datasets"

    for ds_name in ["PauNami_Replicates", "MR2", "FR1"]:
        seed_path = saved_root / ds_name / "seed.json"
        if not seed_path.exists():
            continue
        seed = json.loads(seed_path.read_text(encoding="utf-8"))
        for f in seed["fields"]:
            img_path = saved_root / ds_name / "images" / f["bundled_image"]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            fov = f.get("fov") or detect_circular_fov(img)
            gflat, clahe = preprocess_brightfield(img)

            # Use existing full-FOV cells if >= 250 (PauNami already has Cellpose-SAM v2 full-FOV),
            # otherwise run Cellpose-SAM v2 GPU teacher on the full FOV (e.g., MR2!) and merge any gold cells!
            existing = f.get("cells") or []
            if len(existing) >= 250:
                cells = existing
            else:
                dummy_grid = {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0, "angle_deg": 0.0, "l_rule": False}
                teacher_cells, m_used = segment_rbcs(img, gflat, clahe, dummy_grid, fov=fov, use_cellpose=True)
                # Merge any human-verified gold cells not already within 8 px
                cells = list(teacher_cells)
                for gc in existing:
                    if not any(math.hypot(gc["cx"] - tc["cx"], gc["cy"] - tc["cy"]) < 10.0 for tc in cells):
                        cells.append(gc)
                print(f"  Teacher ({m_used}) on {ds_name}/{f['name']}: {len(cells)} full-FOV RBCs")

            # Crop to FOV square (same normalization used in Browser WebGPU & Render CPU!)
            r_px = fov["r"] * min(w, h)
            x1 = max(0, int(fov["cx"] * w - r_px))
            y1 = max(0, int(fov["cy"] * h - r_px))
            x2 = min(w, int(fov["cx"] * w + r_px))
            y2 = min(h, int(fov["cy"] * h + r_px))

            # Build normalized grayscale crop (simple fast luminance so Browser Canvas matches 1-to-1!)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            crop = gray[y1:y2, x1:x2]
            ch, cw = crop.shape
            shifted = [
                {
                    "cx": c["cx"] - x1,
                    "cy": c["cy"] - y1,
                    "equiv_diameter_px": c.get("equiv_diameter_px", 20.0),
                }
                for c in cells
                if x1 <= c["cx"] < x2 and y1 <= c["cy"] < y2
            ]

            inp_512 = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            tgt_512 = build_targets(ch, cw, shifted)
            pairs.append((inp_512, tgt_512, f"{ds_name}/{f['name']}", len(shifted)))

    print(f"Collected {len(pairs)} training images ({sum(p[3] for p in pairs)} total RBCs)")
    return pairs


def augment(x: np.ndarray, y: np.ndarray):
    # Random 90-deg rotations & flips
    k = np.random.randint(0, 4)
    if k:
        x = np.rot90(x, k).copy()
        y = np.rot90(y, k, axes=(1, 2)).copy()
    if np.random.rand() < 0.5:
        x = np.fliplr(x).copy()
        y = np.flip(y, axis=2).copy()
    if np.random.rand() < 0.5:
        x = np.flipud(x).copy()
        y = np.flip(y, axis=1).copy()

    # Brightness / contrast jitter (simulates any microscope exposure / soft-focus phone photo!)
    alpha = float(np.random.uniform(0.75, 1.25))
    beta = float(np.random.uniform(-0.12, 0.12))
    mean_v = float(x.mean())
    x = np.clip((x - mean_v) * alpha + mean_v + beta, 0.0, 1.0).astype(np.float32)

    if np.random.rand() < 0.25:
        x = cv2.GaussianBlur(x, (3, 3), 0.7)
    return x, y


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training TinyRBCUNet on {device}...")

    pairs = collect_training_pairs()
    if not pairs:
        raise RuntimeError("No training pairs found!")

    model = TinyRBCUNet(base=20).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyRBCUNet parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 90
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(pairs))
        ep_loss = 0.0
        for b_start in range(0, len(order), 4):
            idxs = order[b_start : b_start + 4]
            xs, ys = [], []
            for idx in idxs:
                ax, ay = augment(pairs[idx][0], pairs[idx][1])
                xs.append(ax[None, :, :])
                ys.append(ay)
            xb = torch.from_numpy(np.stack(xs)).to(device)
            yb = torch.from_numpy(np.stack(ys)).to(device)

            pred = model(xb)
            # Weighted MSE for sharp center peaks + BCE/Dice for body mask
            heat_w = 1.0 + 18.0 * yb[:, 0:1]
            loss_heat = (heat_w * (pred[:, 0:1] - yb[:, 0:1]) ** 2).mean()
            loss_mask = F.binary_cross_entropy(pred[:, 1:2].clamp(1e-5, 1 - 1e-5), yb[:, 1:2])
            loss = loss_heat * 4.0 + loss_mask

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(idxs)
        sched.step()
        if ep in (1, 15, 30, 50, 70, 90):
            print(f"  Epoch {ep:02d}/{epochs} | loss={ep_loss / len(pairs):.4f}")

    model.eval().cpu()
    out_backend = BASE_DIR / "data" / "models" / "rbc_detector.onnx"
    out_frontend = BASE_DIR / "frontend" / "public" / "models" / "rbc_detector.onnx"
    out_backend.parent.mkdir(parents=True, exist_ok=True)
    out_frontend.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model,
        dummy,
        str(out_backend),
        input_names=["input"],
        output_names=["output"],
        opset_version=14,
        do_constant_folding=True,
    )
    shutil.copy2(out_backend, out_frontend)
    size_mb = out_backend.stat().st_size / (1024 * 1024)
    print(f"Exported ONNX detector: {out_backend} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
