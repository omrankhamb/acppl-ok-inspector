"""
================================================================================
FILE: train_sticker_classifier.py
PURPOSE: Dataset Builder & Trainer for the `StickerOKNet` PyTorch CNN Model.
================================================================================

WHAT THIS FILE DOES (IN SIMPLE ENGLISH):
Teaches a tiny, fast neural network (`StickerOKNet`, ~45,000 parameters) to tell
the difference between a REAL printed "ACPPL OK" sticker (in any color or rotation)
and false look-alikes (blank colored tape, metal glare, logos, or marker writing):
  1. Auto-finds the real green sticker box in all 240 OK BMP images.
  2. Recolors each real sticker into 7 colors (Green, Yellow, White, Blue, Orange,
     Red, Cyan) and rotates it 4 ways (0°, 90°, 180°, 270°) so the AI learns to
     focus on the printed "OK" text pattern instead of sticker color.
  3. Collects hard-negative patches from all 518 NOTOKAY images (handwriting,
     bright glare, metal logos) plus blurred "blank tape" fakes.
  4. Trains `StickerOKNet` for 14 epochs and saves the best weights to
     `weights/sticker_ok_cnn.pt` plus stats in `weights/sticker_model_meta.json`.

LIBRARIES USED AND WHY WE NEED THEM:
  - glob, json, os, random, time : File scanning, metadata export, seeds, timing.
  - concurrent.futures           : ThreadPoolExecutor import (parallel utility).
  - cv2 (OpenCV)                 : Perspective warping, HSV recoloring, CLAHE, contours.
  - numpy (np)                   : Fast matrix math for patches and synthetic noise.
  - torch, torch.nn, DataLoader  : PyTorch deep-learning framework used to build
                                   `StickerOKNet`, run backpropagation, and save weights.
"""

from __future__ import annotations

import glob
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")


# ==============================================================================
# CLASS: StickerOKNet (inherits from PyTorch's nn.Module)
# ==============================================================================
# SIMPLE EXPLANATION:
# A lightweight Convolutional Neural Network (CNN) image classifier:
#   - Input  : 1x64x64 grayscale CLAHE-enhanced straightened sticker patch.
#   - Layers : 4 Conv2d + BatchNorm + ReLU + Pooling blocks extract visual stroke
#              features (curved 'O', angled 'K', rectangular border).
#   - Output : 1 score (passed through sigmoid -> 0.0 to 1.0 probability that
#              this patch is a genuine printed "OK" sticker).
class StickerOKNet(nn.Module):
    """Compact ~45K-param CNN operating on 1x64x64 CLAHE contrast-normalized upright quad patches."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32

            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16

            nn.Conv2d(32, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8

            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),  # 64 x 4 x 4 = 1024
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: runs image batch `(B, 1, 64, 64)` through CNN layers -> returns `(B,)` logits."""
        return self.classifier(self.features(x)).squeeze(-1)


_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """
    HOW THIS FUNCTION WORKS:
    Sorts 4 arbitrary corner points clockwise: `[top-left, top-right, bottom-right, bottom-left]`.
    Uses (x+y) sum for top-left (smallest) & bottom-right (largest), and (y-x) diff for
    top-right (smallest) & bottom-left (largest), so perspective warping never twists the image.
    """
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_quad_to_normalized_patch(bgr_img: np.ndarray, box_pts: np.ndarray, size: int = 64) -> np.ndarray:
    """
    HOW THIS FUNCTION WORKS:
    Turns any tilted, differently colored sticker into one standard look for the CNN:
      1. Orders the 4 corners and perspective-warps the box into a flat `64x64` square.
      2. Blends grayscale luminance (55%) with max(R,G,B) channel (45%) so dark "OK"
         ink stands out strongly on ANY background color (even dark blue or red!).
      3. Applies CLAHE local contrast equalization to cancel out dim/bright shadows.
    """
    rect = order_quad_points(box_pts.astype(np.float32))
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(bgr_img, M, (size, size), flags=cv2.INTER_LINEAR)

    # Color-invariant conversion: combine luminance and max-channel contrast so dark ink on ANY
    # bright/colored sticker background (green, yellow, white, blue, orange, red) has crisp contrast
    b, g, r = cv2.split(warped)
    max_c = np.maximum(np.maximum(r, g), b)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    blended = cv2.addWeighted(gray, 0.55, max_c, 0.45, 0)
    norm = _CLAHE.apply(blended)
    return norm


def recolor_sticker_crop(bgr_crop: np.ndarray, mode: str) -> np.ndarray:
    """
    HOW THIS FUNCTION WORKS:
    Creates synthetic training/test copies of a green sticker in White, Yellow, Blue,
    Orange, Red, or Cyan by shifting ONLY the HSV Hue/Saturation of the green paper
    pixels while leaving the dark black "OK" ink and dark metal untouched!
    """
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Chromatic green paper background (excludes dark black printed ink & dark metal)
    green_bg = (h >= 28) & (h <= 98) & (s >= 50) & (v >= 50)

    if mode == "yellow":
        h[green_bg] = 26.0
        s[green_bg] = np.clip(s[green_bg] * 0.95, 110, 255)
        v[green_bg] = np.clip(v[green_bg] * 1.12, 55, 255)
    elif mode == "white":
        s[green_bg] = np.clip(s[green_bg] * 0.08, 0, 20)
        v[green_bg] = np.clip(v[green_bg] * 1.18 + 18.0, 70, 252)
    elif mode == "blue":
        h[green_bg] = 108.0
        s[green_bg] = np.clip(s[green_bg] * 0.95, 115, 255)
    elif mode == "orange":
        h[green_bg] = 13.0
        s[green_bg] = np.clip(s[green_bg] * 1.0, 130, 255)
        v[green_bg] = np.clip(v[green_bg] * 1.08, 55, 255)
    elif mode == "red":
        h[green_bg] = 3.0
        s[green_bg] = np.clip(s[green_bg] * 1.0, 130, 255)
    elif mode == "cyan":
        h[green_bg] = 88.0
        s[green_bg] = np.clip(s[green_bg] * 0.95, 110, 255)

    out_hsv = np.stack([np.clip(h, 0, 179), np.clip(s, 0, 255), np.clip(v, 0, 255)], axis=-1).astype(np.uint8)
    return cv2.cvtColor(out_hsv, cv2.COLOR_HSV2BGR)


def add_mobile_camera_augmentations(patch: np.ndarray) -> np.ndarray:
    """Simulate mobile/webcam screen capture artifacts: LCD moire scanlines, glare, blur & JPEG noise."""
    out = patch.astype(np.float32)
    h, w = out.shape[:2]

    # 1. Synthetic LCD moire scanlines (vertical or horizontal sinusoidal stripes)
    if random.random() < 0.70:
        period = random.uniform(3.2, 8.5)
        amp = random.uniform(14.0, 40.0)
        phase = random.uniform(0.0, 2.0 * np.pi)
        if random.random() < 0.75:
            xs = np.arange(w, dtype=np.float32)[None, :]
            wave = amp * np.sin(2.0 * np.pi * xs / period + phase)
        else:
            ys = np.arange(h, dtype=np.float32)[:, None]
            wave = amp * np.sin(2.0 * np.pi * ys / period + phase)
        out = out + wave

    # 2. Soft glare / brightness / contrast jitter
    alpha = random.uniform(0.78, 1.22)
    beta = random.uniform(-22.0, 22.0)
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)

    # 3. Mild camera defocus or JPEG compression artifacts
    if random.random() < 0.45:
        out = cv2.GaussianBlur(out, (3, 3), random.uniform(0.4, 0.9))
    if random.random() < 0.45:
        q = random.randint(45, 82)
        _, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return out


def extract_green_gt_quad(img: np.ndarray) -> Optional[np.ndarray]:
    """
    HOW THIS FUNCTION WORKS:
    Automatically locates the real green sticker's 4-corner box in the original OK
    dataset images (using HSV green masking + largest contour minAreaRect) so we
    don't have to manually label 240 images by hand!
    """
    h, w = img.shape[:2]
    scale = 4
    small = cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (30, 55, 45), (95, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_area = 0.0
    best_box = None
    for c in cnts:
        a = cv2.contourArea(c) * 16.0
        if a > 30000 and a > best_area:
            rect = cv2.minAreaRect(c)
            (cx, cy), (rw, rh), ang = rect
            full_rect = ((cx * scale, cy * scale), (rw * scale, rh * scale), ang)
            best_box = cv2.boxPoints(full_rect).astype(np.float32)
            best_area = a
    return best_box


def build_dataset_and_train() -> None:
    """
    HOW THIS FUNCTION WORKS (FULL TRAINING PIPELINE):
      1. Fixes random seeds (42) for reproducible results.
      2. Loops over 240 OK images -> extracts real sticker quad -> creates 7 color
         versions x 4 rotations + brightness/corner jitter (positive label = 1.0),
         plus blurred "blank tape" fakes with NO text (negative label = 0.0).
      3. Loops over 518 NOTOKAY images -> mines hard negatives (copper marker writing,
         specular glare, random metal/logo crops; negative label = 0.0).
      4. Splits 80% train / 20% validation, trains `StickerOKNet` for 14 epochs using
         AdamW + CosineAnnealingLR + BCEWithLogitsLoss.
      5. Saves best validation model to `weights/sticker_ok_cnn.pt` and stats JSON.
    """
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    ok_files = sorted(glob.glob(os.path.join(BASE_DIR, "OK", "VCXU-32C", "*.bmp")))
    ng1_files = sorted(glob.glob(os.path.join(BASE_DIR, "NOTOKAY", "okstickermissing", "VCXU-32C", "*.bmp")))
    ng2_files = sorted(glob.glob(os.path.join(BASE_DIR, "NOTOKAY", "holeundersize", "VCXU-32C", "*.bmp")))

    print(f"Auto-annotating {len(ok_files)} OK + {len(ng1_files) + len(ng2_files)} NOTOKAY BMP images...")
    t0 = time.perf_counter()

    # Split sequentially (80% train, 20% val block split to test generalization across unseen rotations/frames)
    n_ok_train = int(len(ok_files) * 0.8)
    train_x, train_y = [], []
    val_x, val_y = [], []

    color_modes = ["green", "yellow", "white", "blue", "orange", "red", "cyan"]

    # 1. Positive samples (real stickers + multi-color & 4-orientation & jitter augmentations)
    auto_annotated_count = 0
    for idx, path in enumerate(ok_files):
        img = cv2.imread(path)
        quad = extract_green_gt_quad(img)
        if quad is None:
            continue
        auto_annotated_count += 1
        is_train = idx < n_ok_train
        target_x = train_x if is_train else val_x
        target_y = train_y if is_train else val_y

        # Extract local ROI around sticker with extra padding for scale/shift jitter
        x0 = max(0, int(quad[:, 0].min()) - 85)
        y0 = max(0, int(quad[:, 1].min()) - 85)
        x1 = min(img.shape[1], int(quad[:, 0].max()) + 85)
        y1 = min(img.shape[0], int(quad[:, 1].max()) + 85)
        roi = img[y0:y1, x0:x1]
        local_quad = quad - np.array([[x0, y0]], dtype=np.float32)
        q_center = np.mean(local_quad, axis=0, keepdims=True)
        q_span = float(np.max(local_quad.max(axis=0) - local_quad.min(axis=0)))

        for cm in color_modes:
            aug_roi = roi if cm == "green" else recolor_sticker_crop(roi, cm)
            # Standard tight patch + mobile-augmented wider/shifted/moire patch
            q_list = [local_quad.copy()]
            if is_train:
                s_jit = random.uniform(0.84, 1.18)
                shift_jit = np.random.uniform(-0.10 * q_span, 0.10 * q_span, size=(1, 2)).astype(np.float32)
                q_mobile = q_center + (local_quad - q_center) * s_jit + shift_jit
                q_mobile += np.random.uniform(-6.0, 6.0, size=q_mobile.shape).astype(np.float32)
                q_list.append(q_mobile)

            for q_idx, q in enumerate(q_list):
                patch = warp_quad_to_normalized_patch(aug_roi, q, size=64)
                for k_rot in range(4):
                    p_rot = np.rot90(patch, k=k_rot).copy()
                    if is_train and (q_idx == 1 or random.random() < 0.55):
                        p_rot = add_mobile_camera_augmentations(p_rot)
                    target_x.append(p_rot)
                    target_y.append(1.0)

                    if q_idx == 0 and cm in ("green", "yellow", "white") and k_rot == 0:
                        blank_tape = cv2.GaussianBlur(p_rot, (31, 31), 10)
                        noise = np.random.normal(0, 5, blank_tape.shape).astype(np.float32)
                        blank_tape = np.clip(blank_tape.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                        target_x.append(blank_tape)
                        target_y.append(0.0)

    # 2. Hard-Negative samples from all 518 NOTOKAY images (copper marker writing, glare, logos, hole, metal)
    all_ng = ng1_files + ng2_files
    for idx, path in enumerate(all_ng):
        # Sample every image (2-4 hard negative patches per image -> ~1,800 real hard negatives)
        img = cv2.imread(path)
        h, w = img.shape[:2]
        is_train = (idx % 5) != 0
        target_x = train_x if is_train else val_x
        target_y = train_y if is_train else val_y

        # Mine high-saturation regions (copper marker handwriting!) and bright glare regions
        small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # Copper marker + specular glare mask
        interesting = ((hsv[:, :, 1] > 45) | (hsv[:, :, 2] > 145)).astype(np.uint8) * 255
        interesting = cv2.morphologyEx(interesting, cv2.MORPH_DILATE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(interesting, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:3]

        for c in cnts:
            if cv2.contourArea(c) < 120:
                continue
            rect = cv2.minAreaRect(c)
            (cx, cy), (rw, rh), ang = rect
            rw = max(rw * 4, 160.0)
            rh = max(rh * 4, 140.0)
            box = cv2.boxPoints(((cx * 4, cy * 4), (min(rw, 450), min(rh, 450)), ang)).astype(np.float32)
            patch = warp_quad_to_normalized_patch(img, box, size=64)
            target_x.append(patch)
            target_y.append(0.0)

        # Random metal/logo crop
        rx = random.randint(120, w - 380)
        ry = random.randint(120, h - 380)
        sw, sh = random.randint(200, 340), random.randint(180, 320)
        rbox = np.array([[rx, ry], [rx + sw, ry], [rx + sw, ry + sh], [rx, ry + sh]], dtype=np.float32)
        target_x.append(warp_quad_to_normalized_patch(img, rbox, size=64))
        target_y.append(0.0)

    print(
        f"Auto-annotated {auto_annotated_count}/{len(ok_files)} OK stickers in {time.perf_counter()-t0:.1f}s | "
        f"Train patches: {len(train_x)} | Val patches: {len(val_x)}"
    )

    X_tr = torch.from_numpy(np.array(train_x, dtype=np.float32) / 255.0).unsqueeze(1)
    Y_tr = torch.from_numpy(np.array(train_y, dtype=np.float32))
    X_va = torch.from_numpy(np.array(val_x, dtype=np.float32) / 255.0).unsqueeze(1)
    Y_va = torch.from_numpy(np.array(val_y, dtype=np.float32))

    train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=128, shuffle=True)

    model = StickerOKNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=14)
    criterion = nn.BCEWithLogitsLoss()

    best_val_acc = 0.0
    t_train = time.perf_counter()
    for epoch in range(1, 15):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_va)
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            val_acc = float((val_preds == Y_va).float().mean().item()) * 100.0

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, "sticker_ok_cnn.pt"))

        if epoch in (1, 5, 10, 14):
            print(
                f"  Epoch {epoch:2d}/14 | Loss: {total_loss/len(X_tr):.4f} | "
                f"Val Accuracy (All 7 Colors + Hard Negatives): {val_acc:.2f}%"
            )

    print(f"Training completed in {time.perf_counter()-t_train:.1f}s | Best Val Accuracy: {best_val_acc:.2f}%")

    # Save training metadata
    meta = {
        "auto_annotated_ok_images": auto_annotated_count,
        "hard_negative_images": len(all_ng),
        "train_patches": int(len(X_tr)),
        "val_patches": int(len(X_va)),
        "supported_sticker_colors": color_modes,
        "best_val_accuracy_pct": round(best_val_acc, 3),
        "weights_path": os.path.join(WEIGHTS_DIR, "sticker_ok_cnn.pt"),
    }
    with open(os.path.join(WEIGHTS_DIR, "sticker_model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    build_dataset_and_train()
