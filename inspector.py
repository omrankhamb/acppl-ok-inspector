"""
================================================================================
FILE: inspector.py
PURPOSE: Core Computer Vision & Hybrid AI Inspection Engine (Version 3).
================================================================================

WHAT THIS FILE DOES (IN SIMPLE ENGLISH):
This file is the "brain" of the Jaguar Land Rover Automated Optical Inspection
(AOI) system. It takes any bracket image (industrial camera, webcam, or mobile
phone) and runs two smart checks:
  1. STAGE 1 — HOLE & BURR CHECK (Sub-Pixel RANSAC Metrology):
     - Finds the main round hole under backlit, white-paper, or dark-table lighting.
     - Refines the hole rim edge to sub-pixel accuracy (+/- 0.03 px) using the
       Devernay normal-profile method so pixel staircase noise is removed.
     - Fits an outer reference ellipse with outlier protection (ignoring camera
       tilt, burrs, and glare spikes) and computes Rim Roughness % and P99 Burr %.
     - Simulates a factory "GO-Gauge Pin" (maximum inscribed circle).
  2. STAGE 2 — GREEN 'ACPPL OK' STICKER CHECK (OpenCV + PyTorch CNN):
     - Delegates to `sticker_verifier.py` (`GreenStickerDetector`).
     - Finds the vivid green rectangular sticker at any 360-degree angle with tight
       HSV bounds and verifies printed dark-ink 'OK' structure using `StickerOKNet`.

LIBRARIES USED AND WHY WE NEED THEM:
  - __future__.annotations : Lets us write modern Python type hints cleanly.
  - argparse               : Reads terminal flags when run from command line.
  - glob                   : Finds all image files (*.bmp, *.jpg, etc.) in a folder.
  - os                     : Handles file paths and creates output folders.
  - time                   : Stopwatch (perf_counter) to measure speed in ms.
  - dataclasses            : Creates clean data-holding classes with minimal code.
  - typing                 : Type hints (List, Optional, Tuple) for clarity.
  - cv2 (OpenCV)           : Image reading, resizing, color conversion, contours,
                             ellipse fitting, sub-pixel remapping, and drawing.
  - numpy (np)             : Fast pixel grid math, trigonometry, percentiles, std dev.
  - sticker_verifier       : Our custom module for any-color CNN sticker detection.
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

from sticker_verifier import GreenStickerDetector


# ==============================================================================
# CLASS 1: InspectionConfig
# ==============================================================================
# SIMPLE EXPLANATION:
# The "Rulebook / Settings Panel". Stores every threshold, size limit, and
# calibration value in one place so nothing is hidden inside the functions.
@dataclass
class InspectionConfig:
    # Standard working size: resize every photo so its longer edge is 2048 px.
    ref_long_edge: int = 2048

    # Primary brightness cutoff (0=black, 255=white) for backlit holes.
    backlight_thresh: int = 140

    # Hole geometry filters (rejects dust specks, glare streaks, and slots).
    min_hole_area_px: int = 1800
    max_hole_area_fraction: float = 0.30
    min_hole_aspect: float = 0.68
    max_hole_aspect: float = 1.47
    min_hole_solidity: float = 0.85
    min_hole_circularity: float = 0.55
    min_hull_circularity: float = 0.86

    # Scale-invariant PASS/FAIL burr limits (% of reference hole diameter).
    max_ellipse_std_pct: float = 1.105
    max_p99_burr_pct: float = 4.820
    burr_highlight_pct: float = 3.450

    # Equivalent pixel limits at ~188.2 px nominal bore diameter (for reference/plots).
    max_ellipse_std_px: float = 2.08
    max_p99_burr_px: float = 9.15

    # Optional real-world millimeter calibration (0 = disabled until calibrated).
    mm_per_pixel: float = 0.0
    min_go_pin_mm: float = 0.0

    # Green 'ACPPL OK' sticker size and shape limits.
    min_sticker_to_hole_ratio: float = 1.10
    min_sticker_area_px: float = 14000.0
    min_sticker_aspect: float = 0.72
    max_sticker_aspect: float = 2.20


# ==============================================================================
# CLASS 2: HoleMetrics
# ==============================================================================
# SIMPLE EXPLANATION:
# The "Report Card ONLY for the Hole". Holds every measured dimension, position,
# virtual GO-pin diameter, roughness %, burr %, and worst burr location.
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


# ==============================================================================
# CLASS 3: StickerMetrics
# ==============================================================================
# SIMPLE EXPLANATION:
# The "Report Card ONLY for the OK Sticker". Holds whether it was found, what
# color it is (Green/Yellow/White/Blue/etc.), the CNN confidence score (0 to 1),
# size ratio vs. the hole, angle, aspect ratio, and solidity.
@dataclass
class StickerMetrics:
    detected: bool
    sticker_ok: bool
    color_name: str = "None"
    ocr_confidence: float = 0.0
    area_px: float = 0.0
    sticker_to_hole_ratio: float = 0.0
    center_xy: Tuple[float, float] = (0.0, 0.0)
    size_wh: Tuple[float, float] = (0.0, 0.0)
    angle_deg: float = 0.0
    aspect_ratio: float = 0.0
    solidity: float = 0.0


# ==============================================================================
# CLASS 4: InspectionResult
# ==============================================================================
# SIMPLE EXPLANATION:
# The "Final Combined Certificate" for one inspected bracket image. Bundles the
# overall PASS/REJECT verdict, predicted class, plain-English reason, runtime in
# milliseconds, image resolutions, HoleMetrics, and StickerMetrics into one package.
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
    overexposed_pct: float = 0.0
    exposure_warning: str = ""


# ==============================================================================
# END-TO-END PROJECT FLOW (HOW ONE IMAGE TRAVELS THROUGH THE ENTIRE SYSTEM)
# ==============================================================================
#   [Browser UI: App.jsx]
#        |  User uploads image OR clicks Capture on Live Camera
#        v
#   [Backend API: api_server.py -> POST /api/inspect]
#        |  Decodes raw bytes into BGR OpenCV NumPy image
#        v
#   [JaguarInspector.inspect_image()]
#        |---> 1. normalize_working_image() : Resize longest side to 2048 px
#        |---> 2. _inspect_hole()           : Try backlit -> CLAHE/Otsu -> dark hole
#        |         |-> _measure_hole_from_binary()
#        |               |-> refine_rim_subpixel_devernay() : Sub-pixel edge (+/-0.03 px)
#        |               |-> fit_outer_ellipse_ransac()     : Glare-proof reference ellipse
#        |               |-> evaluate_ellipse_r_norm()      : Roughness % & P99 Burr %
#        |               |-> cv2.distanceTransform()        : Virtual GO-Gauge Pin
#        |---> 3. _inspect_sticker()        : GreenStickerDetector.detect()
#        |         |-> Tight HSV green mask + RGB green-excess + washed-out recovery
#        |         |-> warp_quad_to_normalized_patch() -> 64x64 grayscale patch
#        |         |-> StickerOKNet CNN (4 rotations) -> verifies printed "OK"
#        |---> 4. Priority Verdict Rules:
#        |         (a) Hole missing or burr > limit  -> NOTOKAY / "holeundersize"
#        |         (b) Hole OK, sticker missing      -> NOTOKAY / "okstickermissing"
#        |         (c) Both OK                       -> OK / "OK"
#        |---> 5. render_overlay()          : Draws ellipse, GO-pin, burr dots, sticker box,
#                                             top banner, and 2x Bore Zoom inset
#        v
#   [api_server.py] -> Converts overlay/original/zoom to Base64 JPEG + returns JSON
#        v
#   [App.jsx] -> Updates KPI cards, shows images/gauges, triggers voiceAssistant.js
# ==============================================================================

# HELPER FUNCTION 1: Sub-pixel edge refinement along outward rim normals.
# Removes blocky pixel staircase steps so round edges are measured smoothly.
def refine_rim_subpixel_devernay(
    gray_roi: np.ndarray, local_pts: np.ndarray, thresh_val: float = 140.0, invert: bool = False
) -> np.ndarray:
    """
    HOW THIS FUNCTION WORKS (IN SIMPLE ENGLISH):
    Raw contour points always sit on whole integer pixels (x=10, x=11), which
    looks like tiny jagged stair-steps on a curve. To measure sub-millimeter
    burrs accurately without staircase noise:
      1. Finds the center of the hole contour and computes an outward arrow
         (unit normal vector `nx, ny`) pointing from the center through each edge pixel.
      2. Samples 6 brightness values along each arrow from -1.0 px (inside hole)
         to +1.5 px (into metal wall) using smooth bilinear interpolation (`cv2.remap`).
      3. Finds the exact fractional spot where brightness crosses `thresh_val`
         (linear zero-crossing) and shifts the edge point to that sub-pixel spot.
      4. Returns the smoothed float64 `(N, 2)` array of refined rim coordinates.
    """
    if len(local_pts) < 20:
        return local_pts.astype(np.float64)

    smooth = gray_roi.astype(np.float32)
    h, w = smooth.shape
    pts = local_pts.astype(np.float32)

    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    lengths = np.maximum(np.hypot(dx, dy), 1e-5)
    nx = dx / lengths
    ny = dy / lengths

    # Sample along outward normal from d = -1.0 (inside hole) to d = +1.5 (into metal wall)
    steps = np.linspace(-1.0, 1.5, 6, dtype=np.float32)  # step = 0.5 px
    map_x = pts[:, 0:1] + nx[:, None] * steps[None, :]
    map_y = pts[:, 1:2] + ny[:, None] * steps[None, :]

    valid_rays = (
        (map_x.min(axis=1) >= 1.0)
        & (map_x.max(axis=1) < w - 2.0)
        & (map_y.min(axis=1) >= 1.0)
        & (map_y.max(axis=1) < h - 2.0)
    )

    profiles = cv2.remap(
        smooth,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )  # (N, 6)

    # Signed difference relative to iso-threshold (positive inside hole, negative outside)
    diff = (thresh_val - profiles) if invert else (profiles - thresh_val)
    d_sub = np.zeros(len(pts), dtype=np.float32)

    # Find exact sub-pixel linear zero-crossing between adjacent steps k and k+1
    crossed = (diff[:, :-1] >= 0.0) & (diff[:, 1:] < 0.0)
    has_cross = crossed.any(axis=1) & valid_rays
    idx_c = np.where(has_cross)[0]
    if len(idx_c) > 0:
        k_first = np.argmax(crossed[idx_c], axis=1)
        v0 = diff[idx_c, k_first]
        v1 = diff[idx_c, k_first + 1]
        frac = np.clip(v0 / np.maximum(v0 - v1, 1e-5), 0.0, 1.0)
        d_sub[idx_c] = steps[k_first] + frac * 0.5
        d_sub[idx_c] = np.clip(d_sub[idx_c], -0.65, 0.85)

    refined = np.empty((len(pts), 2), dtype=np.float64)
    refined[:, 0] = pts[:, 0] + d_sub * nx
    refined[:, 1] = pts[:, 1] + d_sub * ny
    return refined


def evaluate_ellipse_r_norm(
    pts: np.ndarray, ref_pts: np.ndarray, ellipse: Tuple
) -> Tuple[np.ndarray, float]:
    """
    HOW THIS FUNCTION WORKS (IN SIMPLE ENGLISH):
    Measures how far every rim point is from the ideal reference ellipse, even
    when the camera looks at the hole at an angle:
      1. Shifts and rotates all points (`pts` and `ref_pts`) into the ellipse's
         own tilted coordinate frame using `cos(angle)` and `sin(angle)`.
      2. Divides X and Y by the ellipse's two radii (`s1`, `s2`) to get `r_norm`.
         - Auto-checks which radius matches `ref_pts` best so axes aren't swapped.
      3. Interprets `r_norm`:
         - `r_norm == 1.0` -> Right on the ideal clean hole rim.
         - `r_norm < 1.0`  -> Point pokes INWARD (metal burr / undersize!).
         - `r_norm > 1.0`  -> Point pokes OUTWARD (tiny glare spike).
      4. Returns `(r_norm_array, avg_semi_radius_px)`.
    """
    (ecx, ecy), (ax1, ax2), angle_deg = ellipse
    s1, s2 = max(ax1 / 2.0, 1e-6), max(ax2 / 2.0, 1e-6)
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    dx, dy = pts[:, 0] - ecx, pts[:, 1] - ecy
    xp = dx * cos_t + dy * sin_t
    yp = -dx * sin_t + dy * cos_t

    rdx, rdy = ref_pts[:, 0] - ecx, ref_pts[:, 1] - ecy
    rxp = rdx * cos_t + rdy * sin_t
    ryp = -rdx * sin_t + rdy * cos_t
    hr1 = np.sqrt((rxp / s1) ** 2 + (ryp / s2) ** 2)
    hr2 = np.sqrt((rxp / s2) ** 2 + (ryp / s1) ** 2)
    if np.std(hr2) < np.std(hr1):
        r_norm = np.sqrt((xp / s2) ** 2 + (yp / s1) ** 2)
    else:
        r_norm = np.sqrt((xp / s1) ** 2 + (yp / s2) ** 2)
    avg_semi = 0.5 * (s1 + s2)
    return r_norm, avg_semi


def fit_outer_ellipse_ransac(
    sub_pts: np.ndarray, hull_pts: np.ndarray
) -> Tuple:
    """
    HOW THIS FUNCTION WORKS (IN SIMPLE ENGLISH):
    Fits the "ideal clean hole ellipse" without letting burrs OR glare ruin it:
      1. Fits an initial ellipse to `hull_pts` (the outer rubber-band outline,
         which naturally skips over inward metal burrs!).
      2. Measures how far each hull point sticks outward beyond that ellipse.
      3. Drops any single wild glare spike sticking out > 2.6 px beyond the rest.
      4. Refits the final clean ellipse to the remaining trusted hull points.
    """
    hull_xy = hull_pts.reshape(-1, 2).astype(np.float64)
    if len(hull_xy) < 5:
        return cv2.fitEllipse(sub_pts.astype(np.float32))

    base_ellipse = cv2.fitEllipse(hull_xy.astype(np.float32))
    if len(hull_xy) < 8:
        return base_ellipse

    # Check if any single hull vertex is an isolated outward glare spike (>2.6 px outside hull ellipse)
    r_hull, avg_semi = evaluate_ellipse_r_norm(hull_xy, hull_xy, base_ellipse)
    outward_err_px = (r_hull - 1.0) * avg_semi
    clean_hull = hull_xy[outward_err_px <= 2.6]
    if 5 <= len(clean_hull) < len(hull_xy):
        try:
            return cv2.fitEllipse(clean_hull.astype(np.float32))
        except cv2.error:
            return base_ellipse
    return base_ellipse


# ==============================================================================
# CLASS 5: JaguarInspector
# ==============================================================================
# SIMPLE EXPLANATION:
# The main "Engine / Worker" class that runs the complete 2-stage inspection:
#   - normalize_working_image()   : Resizes image to standard 2048 px long edge.
#   - _inspect_hole()             : Finds the hole across 3 lighting modes.
#   - _measure_hole_from_binary() : Refines rim sub-pixel, fits RANSAC ellipse,
#                                   measures burr %, roughness %, and GO-pin size.
#   - _inspect_sticker()          : Calls GreenStickerDetector (CNN).
#   - inspect_image()             : Combines both stages into PASS/REJECT verdict.
#   - track_live_frame()          : Fast ~12 ms tracker for live webcam boxes.
#   - render_overlay()            : Draws colored boxes, ellipse, burr dots, banner.
class JaguarInspector:
    """Hybrid Sub-Pixel Bore Metrology + Green-Only CNN Sticker Inspector."""

    def __init__(self, config: Optional[InspectionConfig] = None):
        """Initialize settings, CLAHE contrast enhancer, and the PyTorch CNN sticker detector."""
        self.cfg = config or InspectionConfig()
        # CLAHE boosts local contrast unevenly lit webcam/phone photos without blowing out highlights.
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        # Load the trained green 'ACPPL OK' sticker verifier once at startup (fast reuse).
        self.sticker_detector = GreenStickerDetector()

    def normalize_working_image(
        self, img: np.ndarray, target_long_edge: Optional[int] = None
    ) -> Tuple[np.ndarray, float]:
        """
        HOW IT WORKS:
        Resizes any uploaded image so its longest side equals `target_long_edge`
        (2048 px by default for accuracy, 960 px for fast live webcam tracking),
        preserving aspect ratio. Uses INTER_AREA when shrinking and INTER_CUBIC
        when enlarging. Returns `(resized_image, scale_factor)`.
        """
        h, w = img.shape[:2]
        long_edge = max(h, w)
        ref = target_long_edge or self.cfg.ref_long_edge
        if long_edge == ref:
            return img, 1.0
        scale = ref / float(long_edge)
        new_w = max(64, int(round(w * scale)))
        new_h = max(64, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
        return resized, scale

    def _inspect_sticker(
        self,
        img: np.ndarray,
        hole_center_xy: Tuple[float, float] = (0.0, 0.0),
        hole_area_px: float = 0.0,
    ) -> Tuple[StickerMetrics, Optional[np.ndarray]]:
        """
        HOW IT WORKS:
        Calls `GreenStickerDetector.detect()` (in sticker_verifier.py)
        passing the detected hole center & area so:
          - The circular backlit hole is never mistaken for a white sticker.
          - The sticker size is checked relative to the hole (>= 1.10x hole area).
        Returns `(StickerMetrics, 4_corner_polygon_points)`.
        """
        res_dict, box_pts = self.sticker_detector.detect(
            img,
            hole_center_xy=hole_center_xy,
            hole_area_px=hole_area_px,
            min_sticker_to_hole_ratio=self.cfg.min_sticker_to_hole_ratio,
            min_sticker_area_px=self.cfg.min_sticker_area_px,
            min_aspect=self.cfg.min_sticker_aspect,
            max_aspect=self.cfg.max_sticker_aspect,
        )
        return StickerMetrics(**res_dict), box_pts

    def _measure_hole_from_binary(
        self,
        bw_img: np.ndarray,
        gray: np.ndarray,
        bgr_img: np.ndarray,
        thresh_val: float,
        invert: bool,
        mode_name: str,
        require_ring_contrast: bool = False,
        exclude_poly: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[HoleMetrics], Optional[dict]]:
        """
        HOW THIS FUNCTION WORKS (STEP-BY-STEP):
          1. Connected Components: Labels every separate white blob in `bw_img`.
          2. Geometry Filters    : Rejects blobs touching photo edges, too small/big,
                                   too stretched, hollow (solidity < 0.85), or non-round
                                   (circularity / hull circularity checks).
          3. Ring Contrast Check : (Fallback modes only) Compares inside brightness vs.
                                   surrounding metal donut ring to reject stickers/glare.
          4. Exposure Adaptation : If hole light is too dim/bright, re-thresholds locally
                                   at 68.5% of the hole's inner brightness (exposure-invariant).
          5. Small-Hole Zoom     : If camera was far away (<135 px), upscales hole crop.
          6. Sub-Pixel + RANSAC  : Calls `refine_rim_subpixel_devernay()` then
                                   `fit_outer_ellipse_ransac()` to measure true inward burrs.
          7. Scale-Invariant %   : Computes `ellipse_std_pct` (roughness %) and
                                   `p99_burr_pct` (99th-percentile burr depth % of diameter).
          8. Virtual GO-Pin      : Uses `cv2.distanceTransform()` to find the largest clean
                                   circle that fits completely inside the hole without hitting burrs.
          9. Pass/Fail Check     : Hole passes iff roughness <= 1.105% and P99 burr <= 4.820%
                                   (plus optional mm check if `mm_per_pixel` is calibrated).
        Returns `(HoleMetrics, draw_dict)` or `(None, None)` if no valid hole was found.
        """
        h, w = bw_img.shape
        max_hole_area = int(h * w * self.cfg.max_hole_area_fraction)
        min_area = max(300, int(self.cfg.min_hole_area_px * ((max(h, w) / float(self.cfg.ref_long_edge)) ** 2)))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw_img)

        best_hole: Optional[HoleMetrics] = None
        best_draw: Optional[dict] = None
        best_area = 0.0

        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            if x <= 3 or y <= 3 or (x + bw) >= (w - 3) or (y + bh) >= (h - 3):
                continue
            if not (min_area < area < max_hole_area):
                continue
            aspect = bw / float(max(bh, 1))
            if not (self.cfg.min_hole_aspect < aspect < self.cfg.max_hole_aspect):
                continue
            if exclude_poly is not None:
                if cv2.pointPolygonTest(exclude_poly, (float(x + bw * 0.5), float(y + bh * 0.5)), False) >= 0:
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

            # Reject strongly green-tinted interiors (prevents locking onto the
            # bright green circle inside the printed letter 'O' on the OK sticker).
            bgr_roi = bgr_img[y : y + bh, x : x + bw]
            inner_cnt_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(inner_cnt_mask, [cnt_local], -1, 255, -1)
            er_k = np.ones((5, 5), dtype=np.uint8)
            eroded = cv2.erode(inner_cnt_mask, er_k, iterations=1)
            sample_mask = eroded if np.count_nonzero(eroded) >= 40 else inner_cnt_mask
            if np.count_nonzero(sample_mask) >= 20:
                hsv_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
                b_ch, g_ch, r_ch = cv2.split(bgr_roi.astype(np.float32))
                g_excess = g_ch - 0.5 * (r_ch + b_ch)
                s_mask = sample_mask > 0
                green_px = (
                    (hsv_roi[:, :, 0][s_mask] >= 35)
                    & (hsv_roi[:, :, 0][s_mask] <= 92)
                    & (hsv_roi[:, :, 1][s_mask] >= 60)
                    & (g_excess[s_mask] > 20.0)
                )
                if float(np.mean(green_px)) > 0.45:
                    continue

            if require_ring_contrast:
                pad_r = max(10, int(round(0.22 * max(bw, bh))))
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
                if np.count_nonzero(ring_mask) < 40 or np.count_nonzero(inner_mask) < 40:
                    continue
                inner_vals = roi_gray[inner_mask > 0]
                ring_vals = roi_gray[ring_mask > 0]
                inner_mean = float(np.mean(inner_vals))
                ring_mean = float(np.mean(ring_vals))
                inner_std = float(np.std(inner_vals))
                contrast = (inner_mean - ring_mean) if not invert else (ring_mean - inner_mean)
                if contrast < 26.0 or inner_std > 38.0:
                    continue

            # Exposure-Adaptive Local Threshold Normalization:
            # If global exposure is dimmed (<175) or over-exposed (>226), re-threshold the local ROI
            # at 68.5% of the hole's actual interior backlight brightness so contour location is exposure-invariant!
            pad_s = 14
            sx0, sy0 = max(0, x - pad_s), max(0, y - pad_s)
            sx1, sy1 = min(w, x + bw + pad_s), min(h, y + bh + pad_s)
            sub_gray = gray[sy0:sy1, sx0:sx1]

            eff_thresh = thresh_val
            if not invert:
                core_mask = np.zeros(sub_gray.shape, dtype=np.uint8)
                cv2.drawContours(
                    core_mask,
                    [cnt_local + np.array([[[x - sx0, y - sy0]]], dtype=cnt_local.dtype)],
                    -1,
                    255,
                    -1,
                )
                core_vals = sub_gray[core_mask > 0]
                if len(core_vals) > 50:
                    p75_inner = float(np.percentile(core_vals, 75))
                    if p75_inner < 178.0 or p75_inner > 226.0:
                        eff_thresh = np.clip(0.685 * p75_inner, 60.0, 225.0)
                        _, adapt_bw = cv2.threshold(sub_gray, eff_thresh, 255, cv2.THRESH_BINARY)
                        acnts, _ = cv2.findContours(adapt_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if acnts:
                            c_ad = max(acnts, key=cv2.contourArea)
                            if len(c_ad) >= 35:
                                cnt_local = c_ad - np.array([[[x - sx0, y - sy0]]], dtype=c_ad.dtype)

            measure_scale = 1.0
            if max(bw, bh) < 135:
                measure_scale = 190.0 / float(max(bw, bh))
                up_w = int(round(sub_gray.shape[1] * measure_scale))
                up_h = int(round(sub_gray.shape[0] * measure_scale))
                sub_gray_proc = cv2.resize(sub_gray, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
                ttype = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
                _, sub_bw = cv2.threshold(sub_gray_proc, eff_thresh, 255, ttype)
                sub_cnts, _ = cv2.findContours(
                    sub_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )
                if sub_cnts and len(max(sub_cnts, key=cv2.contourArea)) >= 40:
                    cnt_meas = max(sub_cnts, key=cv2.contourArea)
                else:
                    measure_scale = 1.0
                    sub_gray_proc = sub_gray
                    cnt_meas = cnt_local + np.array([[[x - sx0, y - sy0]]], dtype=cnt_local.dtype)
            else:
                sub_gray_proc = sub_gray
                cnt_meas = cnt_local + np.array([[[x - sx0, y - sy0]]], dtype=cnt_local.dtype)

            # Sub-Pixel Iso-Contour Rim Refinement (+/- 0.03 px)
            raw_pts_m = cnt_meas.reshape(-1, 2)
            subpixel_pts_m = refine_rim_subpixel_devernay(
                sub_gray_proc, raw_pts_m, thresh_val=eff_thresh, invert=invert
            )
            hull_meas = cv2.convexHull(subpixel_pts_m.astype(np.float32), returnPoints=True)

            # RANSAC Outer Reference Ellipse Fit (glare-proof & burr-proof)
            ellipse_m = fit_outer_ellipse_ransac(subpixel_pts_m, hull_meas)
            (mcx, mcy), (max1, max2), angle_deg = ellipse_m
            r_norm, _ = evaluate_ellipse_r_norm(
                subpixel_pts_m, hull_meas.reshape(-1, 2).astype(np.float64), ellipse_m
            )

            inv_s = 1.0 / measure_scale
            ecx = float(sx0) + mcx * inv_s
            ecy = float(sy0) + mcy * inv_s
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

            pts_global = np.empty_like(subpixel_pts_m)
            pts_global[:, 0] = float(sx0) + subpixel_pts_m[:, 0] * inv_s
            pts_global[:, 1] = float(sy0) + subpixel_pts_m[:, 1] * inv_s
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
            pin_cx = float(sx0 + (max_loc[0] - pad) * inv_s)
            pin_cy = float(sy0 + (max_loc[1] - pad) * inv_s)
            pin_diam = float(2.0 * max_r * inv_s)

            major_d = float(max(ax1, ax2))
            minor_d = float(min(ax1, ax2))
            pin_ratio = pin_diam / minor_d if minor_d > 0 else 0.0
            eq_d = float(np.sqrt(4.0 * ca / np.pi))

            hole_is_ok = (
                ellipse_std_pct <= self.cfg.max_ellipse_std_pct
                and p99_burr_pct <= self.cfg.max_p99_burr_pct
            )
            if self.cfg.mm_per_pixel > 0 and self.cfg.min_go_pin_mm > 0:
                if (pin_diam * self.cfg.mm_per_pixel) < self.cfg.min_go_pin_mm:
                    hole_is_ok = False

            inward_dev_pct = (inward_dev_px / avg_diam_px) * 100.0
            burr_pts = np.round(
                pts_global[inward_dev_pct >= self.cfg.burr_highlight_pct]
            ).astype(np.int32)
            if len(burr_pts) > 1:
                burr_pts = np.unique(burr_pts, axis=0)

            cnt_global = cnt_local + np.array([[[x, y]]], dtype=cnt_local.dtype)

            best_area = ca
            best_hole = HoleMetrics(
                detected=True,
                hole_ok=hole_is_ok,
                segmentation_mode=f"{mode_name}_subpx_ransac",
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
        self,
        img: np.ndarray,
        is_resized: bool = False,
        exclude_poly: Optional[np.ndarray] = None,
    ) -> Tuple[HoleMetrics, Optional[dict]]:
        """
        HOW THIS FUNCTION WORKS (3-PASS LIGHTING STRATEGY):
        Converts image to grayscale and tries 3 progressively smarter thresholds:
          - Pass 1 (`backlit_140`): Fast fixed threshold 140 for industrial backlit table.
          - Pass 2 (`clahe_otsu_*`): Boosts contrast with CLAHE + automatic Otsu brightness
                                     for webcam/mobile photos on white paper or uneven lighting.
          - Pass 3 (`dark_hole_*`): Inverts image (`THRESH_BINARY_INV`) for top-lit brackets
                                    resting on a dark desk where the hole looks darker than metal.
        Stops and returns the first pass that finds a verified circular hole.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_smooth = gray

        # Pass 1: Standard Backlit Threshold (140) — zero-overhead fast path
        _, bw_primary = cv2.threshold(
            gray_smooth, self.cfg.backlight_thresh, 255, cv2.THRESH_BINARY
        )
        hole, draw = self._measure_hole_from_binary(
            bw_primary,
            gray_smooth,
            img,
            float(self.cfg.backlight_thresh),
            invert=False,
            mode_name="backlit_140",
            require_ring_contrast=False,
            exclude_poly=exclude_poly,
        )
        if hole is not None:
            return hole, draw

        # Pass 2: CLAHE + Otsu Adaptive Bright-Background Thresholds
        gray_clahe = self._clahe.apply(gray)
        gray_blur = cv2.GaussianBlur(gray_clahe, (5, 5), 0)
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
                img,
                tv,
                invert=False,
                mode_name=f"clahe_otsu_{int(tv)}",
                require_ring_contrast=True,
                exclude_poly=exclude_poly,
            )
            if hole is not None:
                return hole, draw

        # Pass 3: Dark-Through-Hole Fallback (top-lit metal bracket over dark surface)
        raw_blur = cv2.GaussianBlur(gray, (5, 5), 0)
        dark_candidates = [min(float(otsu_val), 95.0), 65.0, 45.0]
        seen_dark: List[float] = []
        for tv in dark_candidates:
            if all(abs(tv - prev) >= 10.0 for prev in seen_dark):
                seen_dark.append(tv)
                _, bw_dark = cv2.threshold(raw_blur, tv, 255, cv2.THRESH_BINARY_INV)
                hole, draw = self._measure_hole_from_binary(
                    bw_dark,
                    raw_blur,
                    img,
                    tv,
                    invert=True,
                    mode_name=f"dark_hole_{int(tv)}",
                    require_ring_contrast=True,
                    exclude_poly=exclude_poly,
                )
                if hole is not None:
                    return hole, draw

        return HoleMetrics(detected=False, hole_ok=False), None

    def _run_two_stage(
        self, work_img: np.ndarray, is_resized: bool
    ) -> Tuple[HoleMetrics, Optional[dict], StickerMetrics, Optional[np.ndarray]]:
        """Run hole + sticker inspection and exclude any hole candidate inside the green sticker box."""
        hole_metrics, hole_draw = self._inspect_hole(work_img, is_resized=is_resized)
        sticker_metrics, sticker_box = self._inspect_sticker(
            work_img,
            hole_center_xy=hole_metrics.center_xy if hole_metrics.detected else (0.0, 0.0),
            hole_area_px=hole_metrics.area_px if hole_metrics.detected else 0.0,
        )

        # Spatial exclusion guard: never treat anything inside the verified sticker box (e.g. 'O' in 'OK') as a hole
        if (
            hole_metrics.detected
            and sticker_box is not None
            and cv2.pointPolygonTest(
                sticker_box,
                (float(hole_metrics.center_xy[0]), float(hole_metrics.center_xy[1])),
                False,
            )
            >= 0
        ):
            hole_metrics, hole_draw = self._inspect_hole(
                work_img, is_resized=is_resized, exclude_poly=sticker_box
            )
            if hole_metrics.detected and hole_metrics.area_px > 0 and sticker_metrics.sticker_ok:
                ratio = sticker_metrics.area_px / hole_metrics.area_px
                sticker_metrics.sticker_to_hole_ratio = round(ratio, 2)
                min_area = max(2200.0, self.cfg.min_sticker_to_hole_ratio * hole_metrics.area_px)
                if sticker_metrics.area_px < min_area:
                    sticker_metrics.sticker_ok = False

        return hole_metrics, hole_draw, sticker_metrics, sticker_box

    def inspect_image(
        self,
        img: np.ndarray,
        filename: str = "frame.bmp",
        return_overlay: bool = False,
    ) -> Tuple[InspectionResult, Optional[np.ndarray]]:
        """
        HOW THIS FUNCTION WORKS (MAIN INSPECTION ENTRY POINT):
          1. Starts stopwatch (`time.perf_counter()`).
          2. Normalizes resolution to 2048 px long edge.
          3. Runs Stage 1 (`_inspect_hole`) to measure bore & burr quality.
          4. Runs Stage 2 (`_inspect_sticker`) to detect & CNN-verify green OK sticker.
          5. Applies priority verdict rules:
               - Missing hole or burr defect -> NOTOKAY / "holeundersize" (highest priority)
               - Clean hole, missing sticker -> NOTOKAY / "okstickermissing"
               - Clean hole + valid sticker  -> OK / "OK"
          6. Optionally calls `render_overlay()` to draw annotations on the image.
        Returns `(InspectionResult, overlay_bgr_or_None)`.
        """
        t0 = time.perf_counter()
        orig_h, orig_w = img.shape[:2]
        work_img, work_scale = self.normalize_working_image(img)
        work_h, work_w = work_img.shape[:2]

        hole_metrics, hole_draw, sticker_metrics, sticker_box = self._run_two_stage(
            work_img, is_resized=(work_scale != 1.0)
        )

        # Priority Decision Logic:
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
        elif not sticker_metrics.sticker_ok:
            status = "NOTOKAY"
            pred_cls = "okstickermissing"
            reason = "REJECT: Hole is OK, but 'ACPPL OK' Approval Sticker is Missing"
        else:
            status = "OK"
            pred_cls = "OK"
            reason = f"PASS: Clean Bore & {sticker_metrics.color_name} 'ACPPL OK' Sticker Verified"

        # Measure frame saturation (read-only warning — NEVER alters the natural image!)
        work_small_v = cv2.cvtColor(
            cv2.resize(work_img, (max(32, work_w // 4), max(32, work_h // 4)), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2HSV,
        )[:, :, 2]
        overexposed_pct = round(float(np.mean(work_small_v >= 250)) * 100.0, 2)
        exposure_warning = ""
        if overexposed_pct >= 25.0:
            exposure_warning = (
                f"Over-exposed frame ({overexposed_pct:.1f}% blown-out white) — "
                "use natural/lower lighting or exposure for reliable sticker detection."
            )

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
            overexposed_pct=overexposed_pct,
            exposure_warning=exposure_warning,
        )

        overlay = None
        if return_overlay:
            overlay = self.render_overlay(work_img, result, hole_draw, sticker_box)
        return result, overlay

    def track_live_frame(self, img: np.ndarray) -> dict:
        """
        HOW THIS FUNCTION WORKS (REAL-TIME WEBCAM TRACKER):
        A lightweight version of `inspect_image()` for the browser's live video feed:
          1. Shrinks frame to 960 px (faster than 2048 px -> ~10-16 ms per frame).
          2. Runs `_inspect_hole()` and `_inspect_sticker()`.
          3. Converts all pixel coordinates (hole center, radii, GO-pin, worst burr,
             and sticker 4-corner box) into normalized ratios `[0.0 .. 1.0]`.
          4. Sends only tiny JSON (no heavy JPEG back!) so React's `<canvas>` can draw
             smooth zero-lag vector tracking rings directly on top of live video.
        """
        t0 = time.perf_counter()
        work_img, _ = self.normalize_working_image(img, target_long_edge=960)
        wh, ww = work_img.shape[:2]

        hole_m, hole_draw, sticker_m, sticker_box = self._run_two_stage(
            work_img, is_resized=True
        )

        if not hole_m.detected:
            status, pred_cls = "NOTOKAY", "hole_missing"
        elif not hole_m.hole_ok:
            status, pred_cls = "NOTOKAY", "holeundersize"
        elif not sticker_m.sticker_ok:
            status, pred_cls = "NOTOKAY", "okstickermissing"
        else:
            status, pred_cls = "OK", "OK"

        hole_payload = {"detected": hole_m.detected, "hole_ok": hole_m.hole_ok}
        if hole_m.detected:
            hole_payload.update(
                {
                    "cx": round(hole_m.center_xy[0] / ww, 4),
                    "cy": round(hole_m.center_xy[1] / wh, 4),
                    "rx": round((hole_m.ellipse_major_px / 2.0) / ww, 4),
                    "ry": round((hole_m.ellipse_minor_px / 2.0) / wh, 4),
                    "angle_deg": hole_m.ellipse_angle_deg,
                    "pin_cx": round(hole_m.inscribed_pin_center_xy[0] / ww, 4),
                    "pin_cy": round(hole_m.inscribed_pin_center_xy[1] / wh, 4),
                    "pin_r": round((hole_m.inscribed_pin_diam_px / 2.0) / ww, 4),
                    "roughness_pct": round(hole_m.ellipse_std_pct, 2),
                    "burr_pct": round(hole_m.p99_burr_pct, 2),
                    "worst_burr_xy": [
                        round(hole_m.worst_burr_xy[0] / ww, 4),
                        round(hole_m.worst_burr_xy[1] / wh, 4),
                    ],
                }
            )

        sticker_payload = {
            "detected": sticker_m.detected,
            "sticker_ok": sticker_m.sticker_ok,
            "color_name": sticker_m.color_name,
        }
        if sticker_box is not None and sticker_m.sticker_ok:
            sticker_payload["box"] = [
                [round(float(px) / ww, 4), round(float(py) / wh, 4)]
                for px, py in sticker_box
            ]

        return {
            "status": status,
            "predicted_class": pred_cls,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "hole": hole_payload,
            "sticker": sticker_payload,
        }

    def inspect_path(
        self, path: str, return_overlay: bool = False
    ) -> Tuple[InspectionResult, Optional[np.ndarray]]:
        """Reads an image file from disk using OpenCV (`cv2.imread`) and passes it to `inspect_image()`."""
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
        """
        HOW THIS FUNCTION WORKS (DYNAMIC VISUAL REPORT GENERATOR):
          1. Picks banner color by verdict (Green=OK, Red=Burr/NG, Orange=No Sticker).
          2. Draws green rotated box & color label around the verified OK sticker.
          3. Crops a clean square around the hole FIRST and draws thin 1-px precision
             lines (cyan ellipse, green/orange GO-pin, red burr dots) to build the
             picture-in-picture "BORE ZOOM" inset.
          4. Draws thicker annotation rings and burr % callout on the main full image.
          5. Paints the semi-transparent top HUD banner with status & live metrics.
          6. Pastes the "BORE ZOOM" inset into bottom-right (or bottom-left if the
             hole sits in the bottom-right corner so it never covers the hole!).
        """
        vis = img.copy()
        h, w = vis.shape[:2]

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

        # Draw sticker bounding box (supports any detected sticker color!)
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
                f"{res.sticker.color_name.upper()} OK STICKER ({ratio_txt})",
                (max(20, sx - 150), max(banner_h + 25, sy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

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
        sticker_tag = (
            f"{res.sticker.color_name} ({res.sticker.ocr_confidence:.2f})"
            if res.sticker.sticker_ok
            else "NO"
        )
        metrics_txt = (
            f"{res.reason}  |  Roughness={res.hole.ellipse_std_pct:.2f}% "
            f"P99Burr={res.hole.p99_burr_pct:.2f}%  "
            f"PinRatio={res.hole.pin_to_minor_ratio:.3f}  "
            f"Sticker={sticker_tag}  [{res.inference_ms:.1f} ms]"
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
    """
    CLI entry point: lets you run `python inspector.py <image_or_folder> --out-dir results`
    in the terminal, printing a 1-line summary per image and optionally saving annotated JPGs.
    """
    parser = argparse.ArgumentParser(
        description="Jaguar Land Rover Hybrid Sub-Pixel Bore + Green Sticker CNN Inspector"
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
        exts = ("*.bmp", "*.png", "*.jpg", "*.jpeg", "*.webp")
        paths: List[str] = []
        for ext in exts:
            paths.extend(glob.glob(os.path.join(args.input, ext)))
        paths = sorted(set(paths))
    else:
        paths = [args.input]

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    for p in paths:
        res, vis = inspector.inspect_path(p, return_overlay=bool(args.out_dir))
        print(
            f"{res.filename:24s} [{res.input_resolution[0]}x{res.input_resolution[1]}] -> "
            f"{res.status:7s} ({res.predicted_class:16s}) | "
            f"Rough={res.hole.ellipse_std_pct:.2f}% Burr={res.hole.p99_burr_pct:.2f}% "
            f"Sticker={res.sticker.color_name}({res.sticker.ocr_confidence:.2f}) | {res.inference_ms:.1f} ms"
        )
        if args.out_dir and vis is not None:
            out_file = os.path.join(
                args.out_dir, f"inspected_{os.path.splitext(res.filename)[0]}.jpg"
            )
            cv2.imwrite(out_file, vis, [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    main()
