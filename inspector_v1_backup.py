"""
Jaguar Land Rover Bracket — Automated Optical Inspection (AOI) Engine
Supports both Industrial Camera (Baumer VCXU-32C 2048x1536 Backlit Table)
and Mobile Phone / USB Webcam images at arbitrary resolutions, zoom levels, and lighting.

Two-Stage Scale- & Rotation-Invariant Inspection Pipeline:
  1. Resolution Normalization:
     - Normalizes any input image (4K/12MP mobile photo, 720p/1080p webcam, or 2048x1536 BMP)
       to a 2048-px long-edge working frame while preserving aspect ratio.
  2. Bore / Hole Gauge & Burr Inspection:
     - Multi-pass segmentation: Primary backlit threshold (fast path), adaptive bright-background
       fallback (Otsu / auto-exposed white paper or screen), and dark-through-hole fallback
       (top-lit bracket over a dark desk/background).
     - Rejects glare, stickers, and rectangular cutouts at any camera distance using circularity
       and convex-hull circularity invariants.
     - Fits an outer reference ellipse to convex-hull vertices to compensate for camera tilt,
       and evaluates rim roughness (EllipseStd %) and 99th-percentile inward burr depth (P99Burr %)
       as a scale-invariant percentage of hole diameter.
  3. Green "ACPPL OK" Sticker Verification:
     - Auto-White-Balance tolerant HSV green segmentation with hole-relative scale-invariant
       area validation (works whether camera is held close or far away).
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class InspectionConfig:
    # Working resolution normalization (long edge in pixels)
    ref_long_edge: int = 2048

    # Primary grayscale threshold for backlit hole against dark metal
    backlight_thresh: int = 140

    # Camera-distance invariant hole area bounds on normalized working frame
    min_hole_area_px: int = 1800
    max_hole_area_fraction: float = 0.30
    min_hole_aspect: float = 0.68
    max_hole_aspect: float = 1.47
    min_hole_solidity: float = 0.85
    min_hole_circularity: float = 0.55
    min_hull_circularity: float = 0.86

    # Scale-invariant burr & bore roughness thresholds (% of reference hole diameter)
    # Across all 758 dataset images:
    #   Good holes (n=558): EllipseStd% max = 1.021%, P99Burr% max = 4.406%
    #   Undersize  (n=200): EllipseStd% min = 1.193%, P99Burr% min = 5.238%
    max_ellipse_std_pct: float = 1.105
    max_p99_burr_pct: float = 4.820
    burr_highlight_pct: float = 3.450

    # Equivalent pixel thresholds at nominal ~188.2 px bore diameter (for reference/plots)
    max_ellipse_std_px: float = 2.08
    max_p99_burr_px: float = 9.15

    # Green "ACPPL OK" sticker HSV & scale-invariant geometry thresholds
    # Widened HSV accommodates mobile/webcam Auto-White-Balance & indoor warm LEDs
    hsv_green_low: Tuple[int, int, int] = (30, 50, 40)
    hsv_green_high: Tuple[int, int, int] = (96, 255, 255)
    min_sticker_to_hole_ratio: float = 1.15
    min_sticker_area_px: float = 15000.0
    min_sticker_aspect: float = 0.75
    max_sticker_aspect: float = 2.15
    min_sticker_solidity: float = 0.70


@dataclass
class HoleMetrics:
    detected: bool
    hole_ok: bool
    segmentation_mode: str = "none"
    center_xy: Tuple[float, float] = (0.0, 0.0)
    bbox_xywh: Tuple[int, int, int, int] = (0, 0, 0, 0)
    area_px: float = 0.0
    eq_diam_px: float = 0.0
    ellipse_major_px: float = 0.0
    ellipse_minor_px: float = 0.0
    ellipse_angle_deg: float = 0.0
    inscribed_pin_center_xy: Tuple[float, float] = (0.0, 0.0)
    inscribed_pin_diam_px: float = 0.0
    pin_to_minor_ratio: float = 0.0
    solidity: float = 0.0
    hull_defect_area_px: float = 0.0
    ellipse_std_px: float = 0.0
    p99_burr_px: float = 0.0
    max_burr_px: float = 0.0
    ellipse_std_pct: float = 0.0
    p99_burr_pct: float = 0.0
    max_burr_pct: float = 0.0
    worst_burr_xy: Tuple[int, int] = (0, 0)


@dataclass
class StickerMetrics:
    detected: bool
    sticker_ok: bool
    area_px: float = 0.0
    sticker_to_hole_ratio: float = 0.0
    center_xy: Tuple[float, float] = (0.0, 0.0)
    size_wh: Tuple[float, float] = (0.0, 0.0)
    angle_deg: float = 0.0
    aspect_ratio: float = 0.0
    solidity: float = 0.0


@dataclass
class InspectionResult:
    filename: str
    status: str                # "OK" or "NOTOKAY"
    predicted_class: str       # "OK", "okstickermissing", or "holeundersize"
    reason: str
    inference_ms: float
    input_resolution: Tuple[int, int]
    working_resolution: Tuple[int, int]
    hole: HoleMetrics
    sticker: StickerMetrics


class JaguarInspector:
    """Scale-, Resolution-, and Rotation-Invariant OpenCV AOI Inspector."""

    def __init__(self, config: Optional[InspectionConfig] = None):
        self.cfg = config or InspectionConfig()
        self._morph_k3 = np.ones((3, 3), dtype=np.uint8)
        self._morph_k5 = np.ones((5, 5), dtype=np.uint8)

    def normalize_working_image(
        self, img: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Normalize input image so its longer edge equals ref_long_edge (2048 px)."""
        h, w = img.shape[:2]
        long_edge = max(h, w)
        if long_edge == self.cfg.ref_long_edge:
            return img, 1.0
        scale = self.cfg.ref_long_edge / float(long_edge)
        new_w = max(64, int(round(w * scale)))
        new_h = max(64, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
        return resized, scale

    def _inspect_sticker(
        self, img: np.ndarray, hole_area_px: float = 0.0
    ) -> Tuple[StickerMetrics, Optional[np.ndarray]]:
        """Detect green 'ACPPL OK' sticker in HSV space with scale-invariant validation."""
        h, w = img.shape[:2]
        scale = 4
        small = cv2.resize(
            img, (max(16, w // scale), max(16, h // scale)), interpolation=cv2.INTER_AREA
        )
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.cfg.hsv_green_low, self.cfg.hsv_green_high)
        # Close small gaps caused by dark handwriting / glare lines, then open tiny noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_k3)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_metrics = StickerMetrics(detected=False, sticker_ok=False)
        best_box: Optional[np.ndarray] = None

        # Dynamic minimum sticker area: relative to detected hole size (zoom-invariant)
        if hole_area_px > 0:
            min_valid_area = max(2500.0, self.cfg.min_sticker_to_hole_ratio * hole_area_px)
        else:
            min_valid_area = max(4000.0, min(self.cfg.min_sticker_area_px, 0.0048 * h * w))

        for cg in cnts:
            area_full = float(cv2.contourArea(cg)) * (scale * scale)
            if area_full < 1800.0:
                continue
            hull = cv2.convexHull(cg)
            hull_area = float(cv2.contourArea(hull))
            solidity = (area_full / (hull_area * scale * scale)) if hull_area > 0 else 0.0
            rect = cv2.minAreaRect(cg)
            (rcx, rcy), (rw, rh), rangle = rect
            if min(rw, rh) <= 1e-3:
                continue
            ar = float(max(rw, rh) / min(rw, rh))

            if (
                self.cfg.min_sticker_aspect <= ar <= self.cfg.max_sticker_aspect
                and solidity >= self.cfg.min_sticker_solidity
                and area_full > best_metrics.area_px
            ):
                is_ok = area_full >= min_valid_area
                ratio = (area_full / hole_area_px) if hole_area_px > 0 else 0.0
                full_rect = (
                    (rcx * scale, rcy * scale),
                    (rw * scale, rh * scale),
                    rangle,
                )
                box_pts = cv2.boxPoints(full_rect).astype(np.int32)
                best_metrics = StickerMetrics(
                    detected=True,
                    sticker_ok=is_ok,
                    area_px=round(area_full, 1),
                    sticker_to_hole_ratio=round(ratio, 2),
                    center_xy=(round(rcx * scale, 1), round(rcy * scale, 1)),
                    size_wh=(round(rw * scale, 1), round(rh * scale, 1)),
                    angle_deg=round(float(rangle), 2),
                    aspect_ratio=round(ar, 3),
                    solidity=round(solidity, 3),
                )
                best_box = box_pts

        return best_metrics, best_box

    def _measure_hole_from_binary(
        self,
        bw_img: np.ndarray,
        gray: np.ndarray,
        thresh_val: float,
        invert: bool,
        mode_name: str,
        require_ring_contrast: bool = False,
    ) -> Tuple[Optional[HoleMetrics], Optional[dict]]:
        """Find primary circular through-hole in a binary mask and compute scale-invariant burr metrics."""
        h, w = bw_img.shape
        max_hole_area = int(h * w * self.cfg.max_hole_area_fraction)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw_img)

        best_hole: Optional[HoleMetrics] = None
        best_draw: Optional[dict] = None
        best_area = 0.0

        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            # Reject regions touching image borders
            if x <= 3 or y <= 3 or (x + bw) >= (w - 3) or (y + bh) >= (h - 3):
                continue
            if not (self.cfg.min_hole_area_px < area < max_hole_area):
                continue
            aspect = bw / float(max(bh, 1))
            if not (self.cfg.min_hole_aspect < aspect < self.cfg.max_hole_aspect):
                continue

            comp = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(
                comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            if not cnts:
                continue
            cnt_local = max(cnts, key=cv2.contourArea)
            ca = float(cv2.contourArea(cnt_local))
            if ca <= best_area or len(cnt_local) < 30:
                continue

            hull_local = cv2.convexHull(cnt_local, returnPoints=True)
            ha = float(cv2.contourArea(hull_local))
            sol = ca / ha if ha > 0 else 0.0
            if sol < self.cfg.min_hole_solidity:
                continue

            perim = float(cv2.arcLength(cnt_local, True))
            hull_perim = float(cv2.arcLength(hull_local, True))
            circ = (4.0 * np.pi * ca / (perim * perim)) if perim > 0 else 0.0
            hull_circ = (
                (4.0 * np.pi * ha / (hull_perim * hull_perim)) if hull_perim > 0 else 0.0
            )
            if (
                circ < self.cfg.min_hole_circularity
                or hull_circ < self.cfg.min_hull_circularity
            ):
                continue

            # For dark-hole or adaptive fallback modes, verify genuine contrast against surrounding metal ring
            if require_ring_contrast:
                pad_r = max(12, int(round(0.22 * max(bw, bh))))
                rx0, ry0 = max(0, x - pad_r), max(0, y - pad_r)
                rx1, ry1 = min(w, x + bw + pad_r), min(h, y + bh + pad_r)
                roi_gray = gray[ry0:ry1, rx0:rx1]
                inner_mask = np.zeros(roi_gray.shape, dtype=np.uint8)
                cnt_roi = cnt_local + np.array([[[x - rx0, y - ry0]]], dtype=cnt_local.dtype)
                cv2.drawContours(inner_mask, [cnt_roi], -1, 255, -1)
                dil_k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * pad_r + 1, 2 * pad_r + 1)
                )
                ring_mask = cv2.subtract(cv2.dilate(inner_mask, dil_k), inner_mask)
                if np.count_nonzero(ring_mask) < 50 or np.count_nonzero(inner_mask) < 50:
                    continue
                inner_vals = roi_gray[inner_mask > 0]
                ring_vals = roi_gray[ring_mask > 0]
                inner_mean = float(np.mean(inner_vals))
                ring_mean = float(np.mean(ring_vals))
                inner_std = float(np.std(inner_vals))
                contrast = (inner_mean - ring_mean) if not invert else (ring_mean - inner_mean)
                # Hole interior must be uniform (not printed text/sticker) and high-contrast vs surrounding metal
                if contrast < 28.0 or inner_std > 36.0:
                    continue

            # Sub-pixel contour refinement if camera was held far away (small apparent hole < 135 px)
            measure_scale = 1.0
            cnt_meas = cnt_local
            hull_meas = hull_local
            origin_x, origin_y = float(x), float(y)

            if max(bw, bh) < 135:
                pad_s = 12
                sx0, sy0 = max(0, x - pad_s), max(0, y - pad_s)
                sx1, sy1 = min(w, x + bw + pad_s), min(h, y + bh + pad_s)
                sub_gray = gray[sy0:sy1, sx0:sx1]
                measure_scale = 190.0 / float(max(bw, bh))
                up_w = int(round(sub_gray.shape[1] * measure_scale))
                up_h = int(round(sub_gray.shape[0] * measure_scale))
                sub_up = cv2.resize(sub_gray, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
                ttype = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
                _, sub_bw = cv2.threshold(sub_up, thresh_val, 255, ttype)
                sub_cnts, _ = cv2.findContours(
                    sub_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )
                if sub_cnts:
                    c_up = max(sub_cnts, key=cv2.contourArea)
                    if len(c_up) >= 40:
                        cnt_meas = c_up
                        hull_meas = cv2.convexHull(c_up, returnPoints=True)
                        origin_x, origin_y = float(sx0), float(sy0)
                    else:
                        measure_scale = 1.0
                else:
                    measure_scale = 1.0

            # Fit outer reference ellipse to convex-hull vertices (undisturbed outer rim)
            ellipse_m = (
                cv2.fitEllipse(hull_meas)
                if len(hull_meas) >= 5
                else cv2.fitEllipse(cnt_meas)
            )
            (mcx, mcy), (max1, max2), angle_deg = ellipse_m
            s1, s2 = max(max1 / 2.0, 1e-6), max(max2 / 2.0, 1e-6)
            theta = np.deg2rad(angle_deg)
            cos_t, sin_t = np.cos(theta), np.sin(theta)

            pts_m = cnt_meas.reshape(-1, 2).astype(np.float64)
            dx, dy = pts_m[:, 0] - mcx, pts_m[:, 1] - mcy
            xp = dx * cos_t + dy * sin_t
            yp = -dx * sin_t + dy * cos_t

            # Verify axis orientation against hull vertices
            hpts_m = hull_meas.reshape(-1, 2).astype(np.float64)
            hdx, hdy = hpts_m[:, 0] - mcx, hpts_m[:, 1] - mcy
            hxp = hdx * cos_t + hdy * sin_t
            hyp = -hdx * sin_t + hdy * cos_t
            hr1 = np.sqrt((hxp / s1) ** 2 + (hyp / s2) ** 2)
            hr2 = np.sqrt((hxp / s2) ** 2 + (hyp / s1) ** 2)
            if np.std(hr2) < np.std(hr1):
                r_norm = np.sqrt((xp / s2) ** 2 + (yp / s1) ** 2)
            else:
                r_norm = np.sqrt((xp / s1) ** 2 + (yp / s2) ** 2)

            # Map ellipse & contour back to working-frame pixel coordinates
            inv_s = 1.0 / measure_scale
            ecx = origin_x + mcx * inv_s
            ecy = origin_y + mcy * inv_s
            ax1 = max1 * inv_s
            ax2 = max2 * inv_s
            ellipse_global = ((float(ecx), float(ecy)), (float(ax1), float(ax2)), float(angle_deg))

            avg_semi = 0.5 * (ax1 + ax2) / 2.0
            avg_diam_px = max(2.0 * avg_semi, 1e-6)
            inward_dev_px = (1.0 - r_norm) * avg_semi

            max_idx = int(np.argmax(inward_dev_px))
            max_burr_px = float(inward_dev_px[max_idx])
            p99_burr_px = float(np.percentile(inward_dev_px, 99))
            ellipse_std_px = float(np.std(inward_dev_px))

            # Scale-invariant percentage metrics (% of reference bore diameter)
            ellipse_std_pct = (ellipse_std_px / avg_diam_px) * 100.0
            p99_burr_pct = (p99_burr_px / avg_diam_px) * 100.0
            max_burr_pct = (max_burr_px / avg_diam_px) * 100.0

            pts_global = np.empty_like(pts_m)
            pts_global[:, 0] = origin_x + pts_m[:, 0] * inv_s
            pts_global[:, 1] = origin_y + pts_m[:, 1] * inv_s
            worst_xy = (
                int(round(pts_global[max_idx, 0])),
                int(round(pts_global[max_idx, 1])),
            )

            # Virtual GO-Gauge Pin: Maximum Inscribed Circle inside filled contour
            pad = 4
            m_bw = int(np.ceil(cnt_meas[:, 0, 0].max())) + 2 * pad + 2
            m_bh = int(np.ceil(cnt_meas[:, 0, 1].max())) + 2 * pad + 2
            filled = np.zeros((m_bh, m_bw), dtype=np.uint8)
            cnt_pad = cnt_meas + np.array([[[pad, pad]]], dtype=cnt_meas.dtype)
            cv2.drawContours(filled, [cnt_pad], -1, 255, -1)
            dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
            _, max_r, _, max_loc = cv2.minMaxLoc(dist)
            pin_cx = float(origin_x + (max_loc[0] - pad) * inv_s)
            pin_cy = float(origin_y + (max_loc[1] - pad) * inv_s)
            pin_diam = float(2.0 * max_r * inv_s)

            major_d = float(max(ax1, ax2))
            minor_d = float(min(ax1, ax2))
            pin_ratio = pin_diam / minor_d if minor_d > 0 else 0.0
            eq_d = float(np.sqrt(4.0 * ca / np.pi))

            # Scale-invariant pass/fail decision
            hole_is_ok = (
                ellipse_std_pct <= self.cfg.max_ellipse_std_pct
                and p99_burr_pct <= self.cfg.max_p99_burr_pct
            )

            inward_dev_pct = (inward_dev_px / avg_diam_px) * 100.0
            burr_pts = np.round(
                pts_global[inward_dev_pct >= self.cfg.burr_highlight_pct]
            ).astype(np.int32)
            if len(burr_pts) > 1:
                burr_pts = np.unique(burr_pts, axis=0)

            cnt_global = (cnt_local + np.array([[[x, y]]], dtype=cnt_local.dtype))

            best_area = ca
            best_hole = HoleMetrics(
                detected=True,
                hole_ok=hole_is_ok,
                segmentation_mode=mode_name,
                center_xy=(round(float(ecx), 2), round(float(ecy), 2)),
                bbox_xywh=(int(x), int(y), int(bw), int(bh)),
                area_px=round(ca, 1),
                eq_diam_px=round(eq_d, 2),
                ellipse_major_px=round(major_d, 2),
                ellipse_minor_px=round(minor_d, 2),
                ellipse_angle_deg=round(float(angle_deg), 2),
                inscribed_pin_center_xy=(round(pin_cx, 2), round(pin_cy, 2)),
                inscribed_pin_diam_px=round(pin_diam, 2),
                pin_to_minor_ratio=round(pin_ratio, 4),
                solidity=round(sol, 4),
                hull_defect_area_px=round(ha - ca, 1),
                ellipse_std_px=round(ellipse_std_px, 4),
                p99_burr_px=round(p99_burr_px, 3),
                max_burr_px=round(max_burr_px, 3),
                ellipse_std_pct=round(ellipse_std_pct, 4),
                p99_burr_pct=round(p99_burr_pct, 3),
                max_burr_pct=round(max_burr_pct, 3),
                worst_burr_xy=worst_xy,
            )
            best_draw = {
                "ellipse": ellipse_global,
                "cnt_global": cnt_global,
                "burr_pts": burr_pts,
            }

        return best_hole, best_draw

    def _inspect_hole(
        self, img: np.ndarray, is_resized: bool = False
    ) -> Tuple[HoleMetrics, Optional[dict]]:
        """Locate primary hole across industrial backlit, mobile white-paper, or top-lit dark-bg setups."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Light denoise only on mobile/webcam resized frames to suppress JPEG/sensor grain
        if is_resized:
            gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        else:
            gray_smooth = gray

        # Pass 1: Standard Backlit Threshold (140) — zero-overhead fast path for industrial station
        _, bw_primary = cv2.threshold(
            gray_smooth, self.cfg.backlight_thresh, 255, cv2.THRESH_BINARY
        )
        hole, draw = self._measure_hole_from_binary(
            bw_primary,
            gray_smooth,
            float(self.cfg.backlight_thresh),
            invert=False,
            mode_name="backlit_140",
            require_ring_contrast=False,
        )
        if hole is not None:
            return hole, draw

        # Pass 2: Adaptive Bright-Background Thresholds (mobile/webcam auto-exposure on white paper/screen)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        otsu_val, _ = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright_candidates: List[float] = []
        for tv in [float(otsu_val), 112.0, 172.0, 92.0, 196.0]:
            if abs(tv - self.cfg.backlight_thresh) >= 12.0 and all(
                abs(tv - prev) >= 10.0 for prev in bright_candidates
            ):
                bright_candidates.append(tv)

        for tv in bright_candidates:
            _, bw_alt = cv2.threshold(gray_blur, tv, 255, cv2.THRESH_BINARY)
            hole, draw = self._measure_hole_from_binary(
                bw_alt,
                gray_blur,
                tv,
                invert=False,
                mode_name=f"adaptive_bright_{int(tv)}",
                require_ring_contrast=True,
            )
            if hole is not None:
                return hole, draw

        # Pass 3: Dark-Through-Hole Fallback (top-lit metal bracket placed on a dark desk/background)
        dark_candidates = [min(float(otsu_val), 95.0), 65.0, 45.0]
        seen_dark: List[float] = []
        for tv in dark_candidates:
            if all(abs(tv - prev) >= 10.0 for prev in seen_dark):
                seen_dark.append(tv)
                _, bw_dark = cv2.threshold(gray_blur, tv, 255, cv2.THRESH_BINARY_INV)
                hole, draw = self._measure_hole_from_binary(
                    bw_dark,
                    gray_blur,
                    tv,
                    invert=True,
                    mode_name=f"dark_hole_{int(tv)}",
                    require_ring_contrast=True,
                )
                if hole is not None:
                    return hole, draw

        return HoleMetrics(detected=False, hole_ok=False), None

    def inspect_image(
        self,
        img: np.ndarray,
        filename: str = "frame.bmp",
        return_overlay: bool = False,
    ) -> Tuple[InspectionResult, Optional[np.ndarray]]:
        """Run complete 2-stage scale-invariant inspection on a BGR image."""
        t0 = time.perf_counter()
        orig_h, orig_w = img.shape[:2]
        work_img, work_scale = self.normalize_working_image(img)
        work_h, work_w = work_img.shape[:2]

        hole_metrics, hole_draw = self._inspect_hole(
            work_img, is_resized=(work_scale != 1.0)
        )
        sticker_metrics, sticker_box = self._inspect_sticker(
            work_img, hole_area_px=hole_metrics.area_px if hole_metrics.detected else 0.0
        )

        # Priority Decision Logic:
        # 1. Dimensional / Bore defect always takes highest reject priority
        if not hole_metrics.detected:
            status = "NOTOKAY"
            pred_cls = "holeundersize"
            reason = "REJECT: Primary Inspection Hole Not Found / Blocked"
        elif not hole_metrics.hole_ok:
            status = "NOTOKAY"
            pred_cls = "holeundersize"
            reason = (
                f"REJECT: Hole Undersize / Inner Burr "
                f"(Roughness={hole_metrics.ellipse_std_pct:.2f}% > {self.cfg.max_ellipse_std_pct:.2f}%, "
                f"P99Burr={hole_metrics.p99_burr_pct:.2f}% > {self.cfg.max_p99_burr_pct:.2f}%)"
            )
        # 2. Check Quality Approval Sticker (Hole is OK, Sticker missing)
        elif not sticker_metrics.sticker_ok:
            status = "NOTOKAY"
            pred_cls = "okstickermissing"
            reason = "REJECT: Hole is OK, but Green 'ACPPL OK' Sticker is Missing"
        # 3. Both dimensional bore and sticker verified
        else:
            status = "OK"
            pred_cls = "OK"
            reason = "PASS: Clean Bore & 'ACPPL OK' Sticker Verified"

        dt_ms = (time.perf_counter() - t0) * 1000.0
        result = InspectionResult(
            filename=filename,
            status=status,
            predicted_class=pred_cls,
            reason=reason,
            inference_ms=round(dt_ms, 2),
            input_resolution=(orig_w, orig_h),
            working_resolution=(work_w, work_h),
            hole=hole_metrics,
            sticker=sticker_metrics,
        )

        overlay = None
        if return_overlay:
            overlay = self.render_overlay(work_img, result, hole_draw, sticker_box)
        return result, overlay

    def inspect_path(
        self, path: str, return_overlay: bool = False
    ) -> Tuple[InspectionResult, Optional[np.ndarray]]:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Unable to read image: {path}")
        return self.inspect_image(
            img, filename=os.path.basename(path), return_overlay=return_overlay
        )

    def render_overlay(
        self,
        img: np.ndarray,
        res: InspectionResult,
        hole_draw: Optional[dict] = None,
        sticker_box: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Render annotated operator overlay on the normalized working image."""
        vis = img.copy()
        h, w = vis.shape[:2]

        # Color theme by verdict
        if res.status == "OK":
            banner_color = (20, 145, 20)
            accent = (0, 230, 0)
        elif res.predicted_class == "holeundersize":
            banner_color = (20, 20, 190)
            accent = (0, 60, 255)
        else:
            banner_color = (0, 110, 215)
            accent = (0, 165, 255)

        banner_h = min(125, max(85, int(h * 0.09)))

        # Draw sticker bounding box
        if sticker_box is not None and res.sticker.sticker_ok:
            cv2.drawContours(vis, [sticker_box], 0, (0, 255, 0), 4)
            sx, sy = int(res.sticker.center_xy[0]), int(res.sticker.center_xy[1])
            ratio_txt = (
                f"{res.sticker.sticker_to_hole_ratio:.1f}x hole"
                if res.sticker.sticker_to_hole_ratio > 0
                else f"{int(res.sticker.area_px / 1000)}k px"
            )
            cv2.putText(
                vis,
                f"OK STICKER ({ratio_txt})",
                (max(20, sx - 130), max(banner_h + 25, sy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # Prepare adaptive-zoomed hole inset BEFORE drawing thick full-frame lines
        inset_img = None
        if res.hole.detected:
            hx, hy, hbw, hbh = res.hole.bbox_xywh
            cx, cy = hx + hbw // 2, hy + hbh // 2
            pad = max(115, int(round(max(hbw, hbh) * 0.80)))
            x0, y0 = max(0, cx - pad), max(0, cy - pad)
            x1, y1 = min(w, cx + pad), min(h, cy + pad)
            raw_crop = img[y0:y1, x0:x1].copy()

            if raw_crop.size > 0:
                if hole_draw is not None:
                    (ecx, ecy), axes, ang = hole_draw["ellipse"]
                    local_ell = ((ecx - x0, ecy - y0), axes, ang)
                    cv2.ellipse(raw_crop, local_ell, (255, 220, 0), 1, cv2.LINE_AA)

                    pin_cx, pin_cy = res.hole.inscribed_pin_center_xy
                    pin_r = max(1, int(round(res.hole.inscribed_pin_diam_px / 2.0)))
                    pin_col = (0, 220, 0) if res.hole.hole_ok else (0, 180, 255)
                    cv2.circle(
                        raw_crop,
                        (int(round(pin_cx - x0)), int(round(pin_cy - y0))),
                        pin_r,
                        pin_col,
                        1,
                        cv2.LINE_AA,
                    )

                    pt_rad = max(2, int(round(max(hbw, hbh) / 95.0)))
                    for bx, by in hole_draw["burr_pts"]:
                        cv2.circle(
                            raw_crop,
                            (int(bx - x0), int(by - y0)),
                            pt_rad,
                            (0, 0, 255),
                            -1,
                        )

                    if not res.hole.hole_ok:
                        wx, wy = res.hole.worst_burr_xy
                        cv2.circle(
                            raw_crop,
                            (int(wx - x0), int(wy - y0)),
                            max(12, int(round(max(hbw, hbh) * 0.08))),
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )

                inset_size = min(420, int(min(w, h - banner_h) * 0.36))
                if inset_size >= 160:
                    inset_img = cv2.resize(
                        raw_crop, (inset_size, inset_size), interpolation=cv2.INTER_CUBIC
                    )
                    cv2.rectangle(
                        inset_img, (0, 0), (inset_size - 1, inset_size - 1), accent, 3
                    )
                    cv2.rectangle(inset_img, (3, 3), (inset_size - 4, 42), (20, 20, 20), -1)
                    hole_tag = (
                        "BORE ZOOM: PASS"
                        if res.hole.hole_ok
                        else "BORE ZOOM: BURR / UNDERSIZE"
                    )
                    cv2.putText(
                        inset_img,
                        hole_tag,
                        (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        accent,
                        2,
                        cv2.LINE_AA,
                    )

        # Draw hole annotations on main canvas
        if res.hole.detected and hole_draw is not None:
            cv2.ellipse(vis, hole_draw["ellipse"], (255, 220, 0), 2, cv2.LINE_AA)
            pcx, pcy = res.hole.inscribed_pin_center_xy
            pr = max(1, int(round(res.hole.inscribed_pin_diam_px / 2.0)))
            pcol = (0, 240, 0) if res.hole.hole_ok else (0, 165, 255)
            cv2.circle(
                vis, (int(round(pcx)), int(round(pcy))), pr, pcol, 2, cv2.LINE_AA
            )
            for bx, by in hole_draw["burr_pts"]:
                cv2.circle(vis, (int(bx), int(by)), 3, (0, 0, 255), -1)
            if not res.hole.hole_ok:
                wx, wy = res.hole.worst_burr_xy
                cv2.circle(vis, (wx, wy), 24, (0, 0, 255), 3, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    f"BURR {res.hole.max_burr_pct:.1f}%",
                    (min(w - 220, wx + 28), max(banner_h + 25, wy + 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 40, 255),
                    2,
                    cv2.LINE_AA,
                )

        # Top HUD Banner
        overlay_bar = vis.copy()
        cv2.rectangle(overlay_bar, (0, 0), (w, banner_h), banner_color, -1)
        cv2.addWeighted(overlay_bar, 0.88, vis, 0.12, 0, vis)

        font_scale_main = min(1.15, max(0.75, w / 1750.0))
        font_scale_sub = min(0.70, max(0.48, w / 2800.0))

        verdict_txt = f"[{res.status}] Class: {res.predicted_class}  |  {res.filename}"
        cv2.putText(
            vis,
            verdict_txt,
            (24, int(banner_h * 0.39)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale_main,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        metrics_txt = (
            f"{res.reason}  |  Roughness={res.hole.ellipse_std_pct:.2f}% "
            f"P99Burr={res.hole.p99_burr_pct:.2f}%  "
            f"PinRatio={res.hole.pin_to_minor_ratio:.3f}  "
            f"Sticker={'YES' if res.sticker.sticker_ok else 'NO'}  [{res.inference_ms:.1f} ms]"
        )
        cv2.putText(
            vis,
            metrics_txt,
            (24, int(banner_h * 0.78)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale_sub,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )

        # Paste zoomed hole HUD in bottom-right (or bottom-left if hole is near bottom-right)
        if inset_img is not None:
            ih, iw = inset_img.shape[:2]
            margin = 20
            if res.hole.center_xy[0] > w * 0.60 and res.hole.center_xy[1] > h * 0.52:
                ix = margin
            else:
                ix = max(0, w - iw - margin)
            iy = max(banner_h + 6, h - ih - margin)
            if iy + ih <= h and ix + iw <= w:
                vis[iy : iy + ih, ix : ix + iw] = inset_img

        return vis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Jaguar Land Rover Bracket OpenCV AOI Inspector (Industrial + Mobile/Webcam)"
    )
    parser.add_argument("input", help="Path to an image (.bmp/.png/.jpg/.webp) or folder of images")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory to save annotated inspection overlay images",
    )
    args = parser.parse_args()

    inspector = JaguarInspector()
    if os.path.isdir(args.input):
        paths = sorted(
            glob.glob(os.path.join(args.input, "*.bmp"))
            + glob.glob(os.path.join(args.input, "*.png"))
            + glob.glob(os.path.join(args.input, "*.jpg"))
            + glob.glob(os.path.join(args.input, "*.jpeg"))
            + glob.glob(os.path.join(args.input, "*.webp"))
        )
    else:
        paths = [args.input]

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    for p in paths:
        res, vis = inspector.inspect_path(p, return_overlay=bool(args.out_dir))
        print(
            f"{res.filename:20s} -> {res.status:7s} ({res.predicted_class:16s}) | "
            f"Roughness={res.hole.ellipse_std_pct:.3f}% P99Burr={res.hole.p99_burr_pct:.2f}% "
            f"GO-Pin={res.hole.inscribed_pin_diam_px:.1f}px Sticker={'YES' if res.sticker.sticker_ok else 'NO'} | "
            f"Mode={res.hole.segmentation_mode} | {res.inference_ms:.1f} ms"
        )
        if args.out_dir and vis is not None:
            out_file = os.path.join(
                args.out_dir, f"inspected_{os.path.splitext(res.filename)[0]}.jpg"
            )
            cv2.imwrite(out_file, vis, [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    main()
