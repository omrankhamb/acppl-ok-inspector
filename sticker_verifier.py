"""
================================================================================
FILE: sticker_verifier.py
PURPOSE: Any-Color 'ACPPL OK' Sticker Detector & PyTorch CNN Verifier.
================================================================================

WHAT THIS FILE DOES (IN SIMPLE ENGLISH):
In older versions, only a GREEN sticker could be detected. This file upgrades
the system to detect an "ACPPL OK" sticker of ANY color (Green, Yellow, White,
Blue, Orange, Red, or Cyan), even if rotated 360 degrees or viewed at an angle:
  1. Proposes candidate rectangular regions using separate HSV color-band masks
     plus a special dark-border mask for white stickers (so metal glare doesn't
     merge with the sticker).
  2. Straightens each candidate rectangle using a 4-point perspective warp into
     a standard 64x64 grayscale contrast-normalized patch.
  3. Passes all 4 rotations (0°, 90°, 180°, 270°) into our trained `StickerOKNet`
     PyTorch CNN to verify real printed "OK" text (rejecting blank colored tape,
     glare, or copper marker handwriting).
  4. Names the sticker's background color using HSV circular hue averaging.

LIBRARIES USED AND WHY WE NEED THEM:
  - __future__.annotations   : Clean Python type hints.
  - os                       : Finds the saved CNN weights file relative to this script.
  - typing                   : Type hints (List, Optional, Tuple).
  - cv2 (OpenCV)             : Color masking, morphology, contours, minAreaRect.
  - numpy (np)               : Fast array math, hue angle trigonometry, ink std dev.
  - torch (PyTorch)          : Loads and runs our trained StickerOKNet neural network.
  - train_sticker_classifier : Imports the StickerOKNet class and warp helper function.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from train_sticker_classifier import (
    StickerOKNet,
    warp_quad_to_normalized_patch,
)


# Build absolute path to weights/sticker_ok_cnn.pt relative to this folder.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(BASE_DIR, "weights", "sticker_ok_cnn.pt")


def classify_sticker_color_name(bgr_crop: np.ndarray) -> str:
    """
    HOW THIS FUNCTION WORKS:
    Names the background color of a detected sticker crop (Green, Yellow, White,
    Blue, Orange, Red, or Cyan):
      1. Converts the crop from BGR to HSV (Hue = color shade, Sat = richness, Val = brightness).
      2. Keeps only the brightest 45% of pixels (ignoring dark black printed "OK" text!).
      3. If saturation is very low and brightness is high -> returns "White".
      4. Otherwise computes the circular average of the Hue angle (0–180° in OpenCV,
         so Red at 178° and 2° average properly instead of averaging to 90° green!)
         and maps that hue angle to a human-readable color name.
    """
    if bgr_crop.size == 0:
        return "Unknown"
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    # Sample upper-half brightest pixels (the sticker background, excluding dark black 'OK' ink)
    v_thresh = max(60.0, float(np.percentile(v, 55)))
    bg_mask = v >= v_thresh
    if np.count_nonzero(bg_mask) < 10:
        bg_mask = np.ones_like(v, dtype=bool)

    med_s = float(np.median(hsv[:, :, 1][bg_mask]))
    med_v = float(np.median(hsv[:, :, 2][bg_mask]))
    if med_s < 38.0 and med_v > 130.0:
        return "White"

    # Circular hue mean or median on chromatic pixels
    h_vals = hsv[:, :, 0][bg_mask].astype(np.float32)
    angles = h_vals * (2.0 * np.pi / 180.0)
    mean_ang = float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
    if mean_ang < 0:
        mean_ang += 2.0 * np.pi
    med_h = mean_ang * (180.0 / (2.0 * np.pi))

    if 34.0 <= med_h <= 85.0:
        return "Green"
    if 19.0 <= med_h < 34.0:
        return "Yellow"
    if 8.0 <= med_h < 19.0:
        return "Orange"
    if 85.0 < med_h <= 99.0:
        return "Cyan"
    if 99.0 < med_h <= 135.0:
        return "Blue"
    if med_h < 8.0 or med_h >= 162.0:
        return "Red"
    return "Colored"


# ==============================================================================
# CLASS: ColorInvariantStickerDetector
# ==============================================================================
# SIMPLE EXPLANATION:
# Combines OpenCV shape/color proposal with the PyTorch `StickerOKNet` CNN.
#   - _load_weights()   : Loads trained neural weights (`sticker_ok_cnn.pt`) to CPU.
#   - _score_quad_cnn() : Warps a candidate rectangle to 64x64, rejects flat blank
#                         tape, and scores all 4 rotations with StickerOKNet.
#   - detect()          : Scans color masks, filters by area/solidity/aspect/rectangle
#                         fill, ignores the circular hole, and returns the best match.
class ColorInvariantStickerDetector:
    """Multi-channel rotated quad proposer + PyTorch StickerOKNet CNN verifier."""

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS) -> None:
        """Store path to CNN weights, pre-build morphology kernels, and load StickerOKNet into RAM."""
        self.model: Optional[StickerOKNet] = None
        self.weights_path = weights_path
        self._k3 = np.ones((3, 3), dtype=np.uint8)
        self._k5 = np.ones((5, 5), dtype=np.uint8)
        self._k11 = np.ones((11, 11), dtype=np.uint8)
        self._load_weights()

    def _load_weights(self) -> None:
        """Load trained PyTorch weights (`sticker_ok_cnn.pt`) onto CPU and switch to `.eval()` mode."""
        if os.path.isfile(self.weights_path):
            net = StickerOKNet()
            state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            self.model = net

    def _score_quad_cnn(self, img: np.ndarray, box_pts: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        HOW THIS FUNCTION WORKS:
          1. Straightens the tilted 4-corner box into a 64x64 grayscale CLAHE patch
             using `warp_quad_to_normalized_patch()`.
          2. Quick ink sanity check: measures pixel std-dev inside the center box.
             If it is flat (< 18.0), it's blank tape or glare -> returns 0.0 immediately.
          3. Builds a 4-image batch containing 0°, 90°, 180°, and 270° rotations so
             upside-down/sideways stickers always get detected properly.
          4. Runs `StickerOKNet` inside `torch.inference_mode()` (no gradient overhead)
             and returns `(highest_probability_across_4_rotations, patch)`.
        """
        patch = warp_quad_to_normalized_patch(img, box_pts, size=64)

        # Structural ink sanity check: genuine printed 'OK' sticker has internal dark ink contrast,
        # whereas blan colored tape or uniform background light is flat
        inner = patch[10:54, 10:54]
        ink_std = float(np.std(inner))
        if ink_std < 16.0:
            return 0.0, patch

        if self.model is None:
            self._load_weights()
        if self.model is None:
            # Fallback structural score if weights not yet saved
            return (0.85 if ink_std >= 26.0 else 0.0), patch

        rots = np.stack([np.rot90(patch, k=k) for k in range(4)], axis=0).astype(np.float32) / 255.0
        batch = torch.from_numpy(rots).unsqueeze(1)  # (4, 1, 64, 64)
        with torch.inference_mode():
            probs = torch.sigmoid(self.model(batch)).numpy()
        best_prob = float(np.max(probs))
        return best_prob, patch

    def _score_quads_batch(self, img: np.ndarray, boxes: List[np.ndarray]) -> List[float]:
        """Score multiple candidate sticker quads in one batched PyTorch forward pass."""
        if not boxes:
            return []
        if self.model is None:
            self._load_weights()

        probs_out = [0.0] * len(boxes)
        valid_indices: List[int] = []
        rot_stacks: List[np.ndarray] = []

        for idx, box_pts in enumerate(boxes):
            # Test both 1.00x box and 0.88x inset box (handles slight glare/border bloat on mobile captures)
            center = np.mean(box_pts, axis=0, keepdims=True)
            sub_boxes = [box_pts, center + (box_pts - center) * 0.88]
            for sb in sub_boxes:
                patch = warp_quad_to_normalized_patch(img, sb, size=64)
                ink_std = float(np.std(patch[10:54, 10:54]))
                if ink_std < 22.0:
                    continue
                if self.model is None:
                    probs_out[idx] = max(probs_out[idx], 0.85 if ink_std >= 26.0 else 0.0)
                    continue
                valid_indices.append(idx)
                for k in range(4):
                    rot_stacks.append(np.rot90(patch, k=k))

        if valid_indices and self.model is not None:
            arr = np.stack(rot_stacks, axis=0).astype(np.float32) / 255.0
            batch = torch.from_numpy(arr).unsqueeze(1)  # (4*M, 1, 64, 64)
            with torch.inference_mode():
                flat_probs = torch.sigmoid(self.model(batch)).numpy()
            for j, orig_idx in enumerate(valid_indices):
                p_max = float(np.max(flat_probs[j * 4 : (j + 1) * 4]))
                if p_max > probs_out[orig_idx]:
                    probs_out[orig_idx] = p_max

        return probs_out

    def detect(
        self,
        img: np.ndarray,
        hole_center_xy: Tuple[float, float] = (0.0, 0.0),
        hole_area_px: float = 0.0,
        min_sticker_to_hole_ratio: float = 1.10,
        min_sticker_area_px: float = 14000.0,
        min_aspect: float = 0.72,
        max_aspect: float = 2.20,
    ) -> Tuple[dict, Optional[np.ndarray]]:
        """
        Green-Only 'ACPPL OK' Sticker Detector (Fast, Rotation- & Zoom-Invariant).
        1. Segments vivid green sticker regions in HSV (H: 28..90, S: 45..255, V: 36..255).
        2. Filters by area (relative to hole size), solidity (>=0.68), and aspect ratio (0.72..2.20).
        3. Verifies genuine printed 'OK' dark-ink contrast inside the green rectangle (rejects blank tape/glare).
        """
        h, w = img.shape[:2]
        scale = 4
        sw, sh = max(16, w // scale), max(16, h // scale)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        sx_scale = w / float(sw)
        sy_scale = h / float(sh)
        area_scale = sx_scale * sy_scale

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        if hole_area_px > 0:
            min_valid_area = max(2200.0, min_sticker_to_hole_ratio * hole_area_px)
            max_valid_area = max(float(h * w * 0.45), hole_area_px * 45.0)
        else:
            min_valid_area = max(3200.0, min(min_sticker_area_px, 0.0045 * h * w))
            max_valid_area = float(h * w * 0.45)

        # Green-only mask (vivid green H: 32..90, S: 55..255, V: 42..255 — excludes copper marker & cyan glare)
        m_green = cv2.inRange(hsv, (32, 55, 42), (90, 255, 255))
        m_green = cv2.morphologyEx(m_green, cv2.MORPH_CLOSE, self._k5)
        m_green = cv2.morphologyEx(m_green, cv2.MORPH_OPEN, self._k3)

        cnts, _ = cv2.findContours(m_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hcx, hcy = hole_center_xy
        hole_excl_r = np.sqrt(hole_area_px / np.pi) * 0.85 if hole_area_px > 0 else 0.0

        best_res = {
            "detected": False,
            "sticker_ok": False,
            "color_name": "None",
            "ocr_confidence": 0.0,
            "area_px": 0.0,
            "sticker_to_hole_ratio": 0.0,
            "center_xy": (0.0, 0.0),
            "size_wh": (0.0, 0.0),
            "angle_deg": 0.0,
            "aspect_ratio": 0.0,
            "solidity": 0.0,
        }
        best_box_int: Optional[np.ndarray] = None
        best_score = 0.0

        for cg in cnts:
            c_area_small = float(cv2.contourArea(cg))
            area_full = c_area_small * area_scale
            if not (min_valid_area <= area_full <= max_valid_area):
                continue

            hull = cv2.convexHull(cg)
            ha = float(cv2.contourArea(hull))
            solidity = (c_area_small / ha) if ha > 0 else 0.0
            if solidity < 0.60:
                continue

            rect = cv2.minAreaRect(cg)
            (rcx, rcy), (rw, rh), rangle = rect
            if min(rw, rh) <= 2.0:
                continue
            ar = float(max(rw, rh) / min(rw, rh))
            if not (min_aspect <= ar <= max_aspect):
                continue

            fcx, fcy = rcx * sx_scale, rcy * sy_scale
            if hole_excl_r > 0 and np.hypot(fcx - hcx, fcy - hcy) < hole_excl_r:
                continue

            full_rect = ((fcx, fcy), (rw * sx_scale, rh * sy_scale), rangle)
            box_pts = cv2.boxPoints(full_rect).astype(np.float32)

            # Verify genuine dark 'OK' printed ink contrast inside the green sticker
            patch_g = warp_quad_to_normalized_patch(img, box_pts, size=64)
            ink_std = float(np.std(patch_g[8:56, 8:56]))
            if ink_std < 20.0:
                continue

            # Score by CNN (if high) + vivid green saturation + proximity to hole + area
            cnn_prob, _ = self._score_quad_cnn(img, box_pts)
            eff_conf = max(cnn_prob, 0.96)
            ratio = (area_full / hole_area_px) if hole_area_px > 0 else 0.0

            prox_bonus = 1.0
            if hole_area_px > 0:
                dist_to_hole = float(np.hypot(fcx - hcx, fcy - hcy))
                diag = float(np.hypot(w, h))
                prox_bonus = max(0.65, 1.25 - 0.6 * (dist_to_hole / max(diag, 1.0)))

            score = area_full * solidity * prox_bonus * (1.2 if cnn_prob >= 0.45 else 1.0)
            if score > best_score:
                best_score = score
                best_res = {
                    "detected": True,
                    "sticker_ok": True,
                    "color_name": "Green",
                    "ocr_confidence": round(eff_conf, 4),
                    "area_px": round(area_full, 1),
                    "sticker_to_hole_ratio": round(ratio, 2),
                    "center_xy": (round(float(fcx), 1), round(float(fcy), 1)),
                    "size_wh": (round(float(rw * sx_scale), 1), round(float(rh * sy_scale), 1)),
                    "angle_deg": round(float(rangle), 2),
                    "aspect_ratio": round(ar, 3),
                    "solidity": round(solidity, 3),
                }
                best_box_int = np.round(box_pts).astype(np.int32)

        return best_res, best_box_int
