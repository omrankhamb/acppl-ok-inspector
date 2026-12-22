"""
================================================================================
FILE: benchmark.py
PURPOSE: Accuracy, Speed & Stress-Test Evaluation Suite for JaguarInspector.
================================================================================

WHAT THIS FILE DOES (IN SIMPLE ENGLISH):
Proves how accurately and reliably the Hybrid v3 inspector performs on:
  1. All 758 real Baumer VCXU-32C BMP dataset images (240 OK, 318 sticker missing,
     200 hole undersize/burr).
  2. An unseen real-world stress suite (~180+ generated test images):
     - Recolored OK stickers (Yellow, White, Blue, Orange, Red, Cyan)
     - Camera zoom / distance shifts (0.55x far, 0.75x mid, 1.30x close-up)
     - Dim & bright exposure shifts (0.72x dark, 1.28x bright)
Saves `benchmark_results.csv`, `benchmark_summary.json`, and sample images.

LIBRARIES USED AND WHY WE NEED THEM:
  - csv                      : Writes the per-image spreadsheet report.
  - glob                     : Scans dataset folders for `*.bmp` files.
  - json                     : Writes the summary metrics JSON file.
  - os                       : Portable folder paths relative to this script.
  - time                     : Measures total wall-clock test runtime.
  - ThreadPoolExecutor       : Runs 8 images in parallel for faster benchmarking.
  - typing                   : Type hints (Dict, List, Tuple).
  - cv2 (OpenCV)             : Loads, resizes, and saves test overlay images.
  - numpy (np)               : Confusion matrix, medians, mins, maxes, exposure math.
  - inspector                : The Hybrid v3 engine under test.
  - train_sticker_classifier : Helper functions to find/recolor stickers in stress tests.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import cv2
import numpy as np

from inspector import InspectionConfig, InspectionResult, JaguarInspector
from train_sticker_classifier import extract_green_gt_quad, recolor_sticker_crop


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["OK", "okstickermissing", "holeundersize"]
DATASET_FOLDERS: Dict[str, str] = {
    "OK": os.path.join(BASE_DIR, "OK", "VCXU-32C"),
    "okstickermissing": os.path.join(BASE_DIR, "NOTOKAY", "okstickermissing", "VCXU-32C"),
    "holeundersize": os.path.join(BASE_DIR, "NOTOKAY", "holeundersize", "VCXU-32C"),
}


def recolor_full_image_sticker(img: np.ndarray, color_mode: str) -> np.ndarray:
    """Finds the green sticker inside a full 2048x1536 OK image and recolors only that box to test unseen colors."""
    out = img.copy()
    quad = extract_green_gt_quad(img)
    if quad is None:
        return recolor_sticker_crop(out, color_mode)
    x0 = max(0, int(quad[:, 0].min()) - 25)
    y0 = max(0, int(quad[:, 1].min()) - 25)
    x1 = min(img.shape[1], int(quad[:, 0].max()) + 25)
    y1 = min(img.shape[0], int(quad[:, 1].max()) + 25)
    out[y0:y1, x0:x1] = recolor_sticker_crop(out[y0:y1, x0:x1], color_mode)
    return out


def run_stress_suite(inspector: JaguarInspector, all_paths: Dict[str, List[str]]) -> dict:
    """
    HOW THIS FUNCTION WORKS (REAL-WORLD GENERALIZATION TEST):
      1. Multi-Color Sticker Test (60 images): Recolors 10 OK images into Yellow, White,
         Blue, Orange, Red, and Cyan and verifies the CNN still detects them all.
      2. Multi-Scale Zoom Test (63 images): Resizes images to 0.55x (far), 0.75x (mid),
         and 1.30x (close-up) across all 3 classes to test distance invariance.
      3. Exposure Shift Test (60 images): Darkens (-28%) and brightens (+28%) images
         across all 3 classes to test lighting robustness.
    """
    # 1. Multi-Color Sticker Generalization (60 full images: 10 each of Yellow, White, Blue, Orange, Red, Cyan)
    ok_samples = all_paths["OK"][::24][:10]
    color_modes = ["yellow", "white", "blue", "orange", "red", "cyan"]
    color_correct = 0
    color_total = 0
    per_color = {}

    samples_dir = os.path.join(BASE_DIR, "results_samples")
    os.makedirs(samples_dir, exist_ok=True)

    for cm in color_modes:
        c_ok = 0
        for idx, p in enumerate(ok_samples):
            img = cv2.imread(p)
            syn = recolor_full_image_sticker(img, cm)
            need_ov = idx == 0 and cm in ("yellow", "white", "blue")
            res, ov = inspector.inspect_image(syn, filename=f"synthetic_{cm}_{os.path.basename(p)}", return_overlay=need_ov)
            if res.predicted_class == "OK":
                c_ok += 1
                color_correct += 1
            color_total += 1
            if need_ov and ov is not None:
                cv2.imwrite(os.path.join(samples_dir, f"multisticker_{cm}_OK.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 93])
        per_color[cm] = f"{c_ok}/{len(ok_samples)}"

    # 2. Multi-Scale / Camera Distance Shifts (60 images: 0.55x, 0.75x, 1.30x across all 3 classes)
    scale_factors = [0.55, 0.75, 1.30]
    scale_correct = 0
    scale_total = 0
    for sf in scale_factors:
        for cls in CLASSES:
            picks = all_paths[cls][::30][:7]
            for p in picks:
                img = cv2.imread(p)
                nh, nw = int(img.shape[0] * sf), int(img.shape[1] * sf)
                interp = cv2.INTER_AREA if sf < 1.0 else cv2.INTER_CUBIC
                scaled = cv2.resize(img, (nw, nh), interpolation=interp)
                res, _ = inspector.inspect_image(scaled, filename=f"scale_{sf}_{os.path.basename(p)}")
                if res.predicted_class == cls:
                    scale_correct += 1
                scale_total += 1

    # 3. Exposure / Lighting Shifts (60 images: 0.72x dim, 1.28x bright across all 3 classes)
    exp_factors = [0.72, 1.28]
    exp_correct = 0
    exp_total = 0
    for ef in exp_factors:
        for cls in CLASSES:
            picks = all_paths[cls][::22][:10]
            for p in picks:
                img = cv2.imread(p)
                shifted = np.clip(img.astype(np.float32) * ef, 0, 255).astype(np.uint8)
                res, _ = inspector.inspect_image(shifted, filename=f"exp_{ef}_{os.path.basename(p)}")
                if res.predicted_class == cls:
                    exp_correct += 1
                exp_total += 1

    tot = color_total + scale_total + exp_total
    corr = color_correct + scale_correct + exp_correct
    return {
        "total_stress_images": tot,
        "total_stress_correct": corr,
        "stress_accuracy_pct": round(corr / max(tot, 1) * 100.0, 2),
        "any_color_sticker_accuracy": f"{color_correct}/{color_total} ({color_correct/color_total*100:.2f}%)",
        "per_sticker_color": per_color,
        "multi_scale_zoom_accuracy": f"{scale_correct}/{scale_total} ({scale_correct/scale_total*100:.2f}%)",
        "exposure_shift_accuracy": f"{exp_correct}/{exp_total} ({exp_correct/exp_total*100:.2f}%)",
    }


def run_benchmark() -> None:
    """
    HOW THIS FUNCTION WORKS:
      1. Collects all 758 BMP files from OK/, NOTOKAY/okstickermissing/, and NOTOKAY/holeundersize/.
      2. Inspects all 758 in parallel across 8 threads via `ThreadPoolExecutor`.
      3. Builds the 3x3 confusion matrix, records any misclassified files, and computes
         median/mean speed and per-class Roughness% / P99Burr% distributions.
      4. Runs `run_stress_suite()` to test unseen colors, zooms, and lighting.
      5. Saves `benchmark_results.csv`, `benchmark_summary.json`, and prints the full report.
    """
    cfg = InspectionConfig()
    inspector = JaguarInspector(cfg)

    all_paths: Dict[str, List[str]] = {}
    tasks: List[Tuple[str, str]] = []
    for cls in CLASSES:
        files = sorted(glob.glob(os.path.join(DATASET_FOLDERS[cls], "*.bmp")))
        all_paths[cls] = files
        for f in files:
            tasks.append((cls, f))

    print(f"Running Hybrid Sub-Pixel RANSAC + CNN Benchmark across {len(tasks)} BMP files...")

    def worker(item: Tuple[str, str]) -> Tuple[str, str, InspectionResult]:
        gt_cls, path = item
        res, _ = inspector.inspect_path(path, return_overlay=False)
        return (gt_cls, path, res)

    t_wall = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(worker, tasks))
    wall_sec = time.perf_counter() - t_wall

    cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((3, 3), dtype=int)
    misclassified: List[dict] = []

    for gt_cls, path, res in records:
        gi = cls_to_idx[gt_cls]
        pi = cls_to_idx[res.predicted_class]
        cm[gi, pi] += 1
        if gi != pi:
            misclassified.append(
                {
                    "file": res.filename,
                    "gt": gt_cls,
                    "pred": res.predicted_class,
                    "reason": res.reason,
                    "roughness_pct": res.hole.ellipse_std_pct,
                    "burr_pct": res.hole.p99_burr_pct,
                    "sticker_ok": res.sticker.sticker_ok,
                    "sticker_conf": res.sticker.ocr_confidence,
                }
            )

    total = len(records)
    correct_3cls = int(np.trace(cm))
    acc_3cls = correct_3cls / max(total, 1) * 100.0
    inf_times = np.array([r[2].inference_ms for r in records])

    # Run 183-image Unseen Perturbation Stress Benchmark
    print("Running Unseen Multi-Color Sticker, Zoom, and Exposure Generalization Suite...")
    stress_report = run_stress_suite(inspector, all_paths)

    # Save CSV
    csv_path = os.path.join(BASE_DIR, "benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "filename",
                "ground_truth",
                "predicted_class",
                "status",
                "correct",
                "inference_ms",
                "segmentation_mode",
                "ellipse_std_pct",
                "p99_burr_pct",
                "pin_to_minor_ratio",
                "sticker_ok",
                "sticker_color",
                "sticker_cnn_conf",
                "sticker_to_hole_ratio",
            ]
        )
        for gt_cls, _, res in records:
            writer.writerow(
                [
                    res.filename,
                    gt_cls,
                    res.predicted_class,
                    res.status,
                    gt_cls == res.predicted_class,
                    res.inference_ms,
                    res.hole.segmentation_mode,
                    res.hole.ellipse_std_pct,
                    res.hole.p99_burr_pct,
                    res.hole.pin_to_minor_ratio,
                    res.sticker.sticker_ok,
                    res.sticker.color_name,
                    res.sticker.ocr_confidence,
                    res.sticker.sticker_to_hole_ratio,
                ]
            )

    feature_stats = {}
    for cls in CLASSES:
        sub = [r[2] for r in records if r[0] == cls]
        r_pct = np.array([s.hole.ellipse_std_pct for s in sub])
        b_pct = np.array([s.hole.p99_burr_pct for s in sub])
        feature_stats[cls] = {
            "roughness_pct": {
                "min": round(float(r_pct.min()), 4),
                "median": round(float(np.median(r_pct)), 4),
                "max": round(float(r_pct.max()), 4),
            },
            "p99_burr_pct": {
                "min": round(float(b_pct.min()), 3),
                "median": round(float(np.median(b_pct)), 3),
                "max": round(float(b_pct.max()), 3),
            },
        }

    summary = {
        "dataset_total_images": total,
        "dataset_three_class_correct": correct_3cls,
        "dataset_three_class_accuracy_pct": round(acc_3cls, 4),
        "confusion_matrix": cm.tolist(),
        "feature_stats_pct": feature_stats,
        "unseen_stress_benchmark": stress_report,
        "timing_ms": {
            "median_ms": round(float(np.median(inf_times)), 2),
            "mean_ms": round(float(inf_times.mean()), 2),
            "wall_seconds": round(wall_sec, 2),
        },
        "misclassified": misclassified,
    }
    json_path = os.path.join(BASE_DIR, "benchmark_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 76)
    print("  HYBRID SUB-PIXEL RANSAC + MULTI-COLOR CNN BENCHMARK REPORT")
    print("=" * 76)
    print(f"1. Original 758-Image Dataset Accuracy : {correct_3cls}/{total} ({acc_3cls:.2f}%)")
    for i, c in enumerate(CLASSES):
        print(f"   - {c:18s}: {cm[i, i]}/{cm[i].sum()} ({cm[i, i]/max(cm[i].sum(),1)*100:.2f}%)")
    if misclassified:
        print(f"   Misclassified ({len(misclassified)}): {misclassified[:5]}")
    print("\n2. Sub-Pixel RANSAC Bore Distributions (% of Bore Diameter):")
    for c in CLASSES:
        fs = feature_stats[c]
        print(
            f"   - {c:18s} | Roughness%: [{fs['roughness_pct']['min']:.3f}, med {fs['roughness_pct']['median']:.3f}, {fs['roughness_pct']['max']:.3f}] "
            f"| BurrP99%: [{fs['p99_burr_pct']['min']:.2f}, med {fs['p99_burr_pct']['median']:.2f}, {fs['p99_burr_pct']['max']:.2f}]"
        )
    print(f"\n3. Unseen Generalization Stress Suite  : {stress_report['total_stress_correct']}/{stress_report['total_stress_images']} ({stress_report['stress_accuracy_pct']:.2f}%)")
    print(f"   - Any-Color Sticker (6 New Colors)  : {stress_report['any_color_sticker_accuracy']} -> {stress_report['per_sticker_color']}")
    print(f"   - Camera Distance / Zoom Shifts     : {stress_report['multi_scale_zoom_accuracy']}")
    print(f"   - Lighting / Exposure Shifts        : {stress_report['exposure_shift_accuracy']}")
    print("=" * 76)


if __name__ == "__main__":
    run_benchmark()
