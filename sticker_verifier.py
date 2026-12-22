"""
================================================================================
FILE: sticker_verifier.py
PURPOSE: Green 'ACPPL OK' Sticker Detector & PyTorch CNN Verifier.
================================================================================

Two-pass green-only detection with strict false-positive protection:
  - Pass 1 (Natural / Industrial / Mobile):
      * Tight HSV green band (H: 35..85, S: 95..255, V: 65..255)
      * MORPH_OPEN(3x3) BEFORE MORPH_CLOSE(5x5) to drop dark metal specks
      * Explicit RGB green-dominance check (median G - 0.5*(R+B) >= 22)
        so greenish glare on bare dark/silver metal NEVER triggers a sticker box
      * Single perspective warp -> dark-ink contrast check -> honest StickerOKNet CNN (>= 0.45)
  - Pass 2 (Over-Exposed / Washed-Out Green Sticker Recovery):
      * Runs ONLY when Pass 1 finds nothing AND the frame is heavily bright/blown out
        (mean_V >= 175 or >= 25% pixels saturated at V >= 250)
      * Groups pale green ink/paper strokes (H: 34..84, S: 42..255, V: 135..255, g_excess >= 16)
      * Requires strict geometry + very high StickerOKNet CNN confidence (>= 0.80)
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from train_sticker_classifier import (
    _CLAHE,
    StickerOKNet,
    order_quad_points,
    warp_quad_to_normalized_patch,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(BASE_DIR, "weights", "sticker_ok_cnn.pt")


class GreenStickerDetector:
    """Tight HSV + RGB green-excess proposer with honest PyTorch StickerOKNet CNN verification."""

    HSV_GREEN_LOW = (35, 95, 65)
    HSV_GREEN_HIGH = (85, 255, 255)

    HSV_WASHED_LOW = (34, 42, 135)
    HSV_WASHED_HIGH = (84, 255, 255)

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS) -> None:
        self.model: Optional[StickerOKNet] = None
        self.weights_path = weights_path
        self._k3 = np.ones((3, 3), dtype=np.uint8)
        self._k5 = np.ones((5, 5), dtype=np.uint8)
        self._k11 = np.ones((11, 11), dtype=np.uint8)
        self._load_weights()

    def _warp_washed_rb_patch(self, bgr_img: np.ndarray, box_pts: np.ndarray, size: int = 64) -> np.ndarray:
        """Use min(R, B) + CLAHE so over-exposed green ink stays high-contrast even when G saturates at 255."""
        rect = order_quad_points(box_pts.astype(np.float32))
        dst = np.array(
            [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(bgr_img, M, (size, size), flags=cv2.INTER_LINEAR)
        b, _, r = cv2.split(warped)
        return _CLAHE.apply(np.minimum(r, b))

    def _load_weights(self) -> None:
        if os.path.isfile(self.weights_path):
            net = StickerOKNet()
            state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            self.model = net

    def _score_patch_cnn(self, patch: np.ndarray) -> float:
        """Run 4-rotation (0/90/180/270) StickerOKNet inference on an already-warped 64x64 patch."""
        if self.model is None:
            self._load_weights()
        if self.model is None:
            return 0.0

        rots = np.stack([np.rot90(patch, k=k) for k in range(4)], axis=0).astype(np.float32) / 255.0
        batch = torch.from_numpy(rots).unsqueeze(1)  # (4, 1, 64, 64)
        with torch.inference_mode():
            probs = torch.sigmoid(self.model(batch)).numpy()
        return float(np.max(probs))

    def _evaluate_mask(
        self,
        img: np.ndarray,
        small_bgr: np.ndarray,
        mask: np.ndarray,
        sx_scale: float,
        sy_scale: float,
        hole_center_xy: Tuple[float, float],
        hole_area_px: float,
        min_valid_area: float,
        max_valid_area: float,
        min_aspect: float,
        max_aspect: float,
        min_solidity: float,
        min_rect_fill: float,
        min_green_excess: float,
        min_ink_std: float,
        min_cnn_prob: float,
        use_washed_rb: bool = False,
    ) -> Tuple[Optional[dict], Optional[np.ndarray]]:
        h, w = img.shape[:2]
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_scale = sx_scale * sy_scale
        hcx, hcy = hole_center_xy
        hole_excl_r = np.sqrt(hole_area_px / np.pi) * 0.85 if hole_area_px > 0 else 0.0

        best_res: Optional[dict] = None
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
            if solidity < min_solidity:
                continue

            rect = cv2.minAreaRect(cg)
            (rcx, rcy), (rw, rh), rangle = rect
            if min(rw, rh) <= 2.0:
                continue
            ar = float(max(rw, rh) / min(rw, rh))
            if not (min_aspect <= ar <= max_aspect):
                continue

            rect_fill = c_area_small / float(rw * rh)
            if rect_fill < min_rect_fill:
                continue

            fcx, fcy = rcx * sx_scale, rcy * sy_scale
            if hole_excl_r > 0 and np.hypot(fcx - hcx, fcy - hcy) < hole_excl_r:
                continue

            # Explicit RGB green-dominance check inside the contour (blocks greenish gray/dark metal glare)
            bx, by, bbw, bbh = cv2.boundingRect(cg)
            crop_s = small_bgr[by : by + bbh, bx : bx + bbw].astype(np.float32)
            cnt_mask = np.zeros((bbh, bbw), dtype=np.uint8)
            cv2.drawContours(cnt_mask, [cg - [bx, by]], -1, 255, -1)
            cm = cnt_mask > 0
            if np.count_nonzero(cm) < 25:
                continue
            b_ch, g_ch, r_ch = crop_s[:, :, 0][cm], crop_s[:, :, 1][cm], crop_s[:, :, 2][cm]
            g_excess_med = float(np.median(g_ch - 0.5 * (r_ch + b_ch)))
            if g_excess_med < min_green_excess:
                continue

            full_rect = ((fcx, fcy), (rw * sx_scale, rh * sy_scale), rangle)
            box_pts = cv2.boxPoints(full_rect).astype(np.float32)

            # Single perspective warp + dark-ink contrast check
            patch = (
                self._warp_washed_rb_patch(img, box_pts, size=64)
                if use_washed_rb
                else warp_quad_to_normalized_patch(img, box_pts, size=64)
            )
            ink_std = float(np.std(patch[8:56, 8:56]))
            if ink_std < min_ink_std:
                continue

            # Honest CNN verification (no artificial 0.96 floor)
            cnn_prob = self._score_patch_cnn(patch)
            if use_washed_rb and cnn_prob < min_cnn_prob:
                # Also check standard luminance blend in case washed sticker had dark ink
                std_patch = warp_quad_to_normalized_patch(img, box_pts, size=64)
                if float(np.std(std_patch[8:56, 8:56])) >= min_ink_std:
                    cnn_prob = max(cnn_prob, self._score_patch_cnn(std_patch))
            if cnn_prob < min_cnn_prob:
                continue

            ratio = (area_full / hole_area_px) if hole_area_px > 0 else 0.0
            prox_bonus = 1.0
            if hole_area_px > 0:
                dist_to_hole = float(np.hypot(fcx - hcx, fcy - hcy))
                diag = float(np.hypot(w, h))
                prox_bonus = max(0.65, 1.25 - 0.6 * (dist_to_hole / max(diag, 1.0)))

            score = area_full * solidity * prox_bonus * (0.5 + 0.5 * cnn_prob)
            if score > best_score:
                best_score = score
                best_res = {
                    "detected": True,
                    "sticker_ok": True,
                    "color_name": "Green",
                    "ocr_confidence": round(cnn_prob, 4),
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

    def detect(
        self,
        img: np.ndarray,
        hole_center_xy: Tuple[float, float] = (0.0, 0.0),
        hole_area_px: float = 0.0,
        min_sticker_to_hole_ratio: float = 1.10,
        min_sticker_area_px: float = 14000.0,
        min_aspect: float = 0.72,
        max_aspect: float = 2.20,
        min_cnn_prob: float = 0.45,
    ) -> Tuple[dict, Optional[np.ndarray]]:
        """
        Detect and CNN-verify a green 'ACPPL OK' sticker in a BGR image.
        Returns `(metrics_dict, 4_corner_polygon_int32_or_None)`.
        """
        h, w = img.shape[:2]
        scale = 4
        sw, sh = max(16, w // scale), max(16, h // scale)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        sx_scale = w / float(sw)
        sy_scale = h / float(sh)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        if hole_area_px > 0:
            min_valid_area = max(2200.0, min_sticker_to_hole_ratio * hole_area_px)
            max_valid_area = max(float(h * w * 0.45), hole_area_px * 45.0)
        else:
            min_valid_area = max(3200.0, min(min_sticker_area_px, 0.0045 * h * w))
            max_valid_area = float(h * w * 0.45)

        empty_res = {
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

        # Pass 1: Normal / Natural Green Sticker (strict saturation + green-excess + CNN >= 0.45)
        m_green = cv2.inRange(hsv, self.HSV_GREEN_LOW, self.HSV_GREEN_HIGH)
        m_green = cv2.morphologyEx(m_green, cv2.MORPH_OPEN, self._k3)
        m_green = cv2.morphologyEx(m_green, cv2.MORPH_CLOSE, self._k5)

        best_res, best_box = self._evaluate_mask(
            img=img,
            small_bgr=small,
            mask=m_green,
            sx_scale=sx_scale,
            sy_scale=sy_scale,
            hole_center_xy=hole_center_xy,
            hole_area_px=hole_area_px,
            min_valid_area=min_valid_area,
            max_valid_area=max_valid_area,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
            min_solidity=0.65,
            min_rect_fill=0.60,
            min_green_excess=22.0,
            min_ink_std=20.0,
            min_cnn_prob=min_cnn_prob,
        )
        if best_res is not None:
            return best_res, best_box

        # Pass 2: Washed-out / Over-exposed Real Green Sticker Recovery (high CNN gate >= 0.80)
        # Only triggers on brightly over-exposed frames so bare dark metal can NEVER trigger it.
        v_ch = hsv[:, :, 2]
        mean_v = float(np.mean(v_ch))
        overexp_frac = float(np.mean(v_ch >= 250))
        if mean_v >= 175.0 or overexp_frac >= 0.25:
            m_wash = cv2.inRange(hsv, self.HSV_WASHED_LOW, self.HSV_WASHED_HIGH)
            small_f = small.astype(np.float32)
            ge_map = small_f[:, :, 1] - 0.5 * (small_f[:, :, 2] + small_f[:, :, 0])
            m_wash = cv2.bitwise_and(m_wash, (ge_map >= 16.0).astype(np.uint8) * 255)
            m_wash = cv2.morphologyEx(m_wash, cv2.MORPH_OPEN, self._k3)
            m_wash = cv2.morphologyEx(m_wash, cv2.MORPH_CLOSE, self._k11)

            wash_res, wash_box = self._evaluate_mask(
                img=img,
                small_bgr=small,
                mask=m_wash,
                sx_scale=sx_scale,
                sy_scale=sy_scale,
                hole_center_xy=hole_center_xy,
                hole_area_px=hole_area_px,
                min_valid_area=min_valid_area,
                max_valid_area=max_valid_area,
                min_aspect=min_aspect,
                max_aspect=max_aspect,
                min_solidity=0.70,
                min_rect_fill=0.62,
                min_green_excess=16.0,
                min_ink_std=22.0,
                min_cnn_prob=0.80,
                use_washed_rb=True,
            )
            if wash_res is not None:
                return wash_res, wash_box

        return empty_res, None


# Backwards-compatible alias for any external scripts importing the old class name
ColorInvariantStickerDetector = GreenStickerDetector
