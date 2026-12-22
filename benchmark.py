"""
================================================================================
FILE: benchmark.py
PURPOSE: Accuracy, Speed & Stress-Test Evaluation Suite for JaguarInspector.
================================================================================

Evaluates the green-only hybrid inspector on:
  1. All 758 Baumer VCXU-32C BMP dataset images (240 OK, 318 sticker missing,
     200 hole undersize/burr).
  2. Stress generalization suite:
     - 360-degree rotations (90, 180, 270 deg)
     - Camera zoom / distance shifts (0.55x far, 0.75x mid, 1.30x close-up)
     - Dim & bright exposure shifts (0.72x dark, 1.28x bright)
     - Fake green patch rejections (blank green, single stripe, random green noise)
Saves `benchmark_results.csv` and `benchmark_summary.json`.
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


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["OK", "okstickermissing", "holeundersize"]
DATASET_FOLDERS: Dict[str, str] = {
    "OK": os.path.join(BASE_DIR, "OK", "VCXU-32C"),
    "okstickermissing": os.path.join(BASE_DIR, "NOTOKAY", "okstickermissing", "VCXU-32C"),
    "holeundersize": os.path.join(BASE_DIR, "NOTOKAY", "holeundersize", "VCXU-32C"),
}


def run_stress_suite(inspector: JaguarInspector, all_paths: Dict[str, List[str]]) -> dict:
    # 1. Rotation invariance (36 images: 90/180/270 deg across all 3 classes)
    rot_correct, rot_total = 0, 0
    for code, label in [
        (cv2.ROTATE_90_CLOCKWISE, "90"),
        (cv2.ROTATE_180, "180"),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, "270"),
    ]:
        for cls in CLASSES:
            for p in all_paths[cls][::60][:4]:
                im = cv2.rotate(cv2.imread(p), code)
                res, _ = inspector.inspect_image(im, filename=f"rot_{label}_{os.path.basename(p)}")
                if res.predicted_class == cls:
                    rot_correct += 1
                rot_total += 1

    # 2. Multi-scale / camera distance shifts (63 images: 0.55x, 0.75x, 1.30x)
    scale_correct, scale_total = 0, 0
    for sf in [0.55, 0.75, 1.30]:
        for cls in CLASSES:
            for p in all_paths[cls][::30][:7]:
                img = cv2.imread(p)
                nh, nw = int(img.shape[0] * sf), int(img.shape[1] * sf)
                interp = cv2.INTER_AREA if sf < 1.0 else cv2.INTER_CUBIC
                scaled = cv2.resize(img, (nw, nh), interpolation=interp)
                res, _ = inspector.inspect_image(scaled, filename=f"scale_{sf}_{os.path.basename(p)}")
                if res.predicted_class == cls:
                    scale_correct += 1
                scale_total += 1

    # 3. Exposure / lighting shifts (60 images: 0.72x dim, 1.28x bright)
    exp_correct, exp_total = 0, 0
    for ef in [0.72, 1.28]:
        for cls in CLASSES:
            for p in all_paths[cls][::22][:10]:
                img = cv2.imread(p)
                shifted = np.clip(img.astype(np.float32) * ef, 0, 255).astype(np.uint8)
                res, _ = inspector.inspect_image(shifted, filename=f"exp_{ef}_{os.path.basename(p)}")
                if res.predicted_class == cls:
                    exp_correct += 1
                exp_total += 1

    # 4. Fake green patch rejection (3 cases — must NOT pass as OK)
    base_ng = cv2.imread(all_paths["okstickermissing"][0])
    fake_cases = [
        ("blank_green", lambda im: cv2.rectangle(im, (120, 120), (500, 420), (40, 180, 40), -1)),
        ("green_1_stripe", lambda im: (cv2.rectangle(im, (120, 120), (500, 420), (40, 180, 40), -1), cv2.line(im, (120, 270), (500, 270), (15, 30, 15), 14))),
        ("green_random_noise", lambda im: im.__setitem__((slice(120, 420), slice(120, 500)), np.clip(np.random.default_rng(42).normal([40, 180, 40], [10, 25, 10], (300, 380, 3)), 0, 255).astype(np.uint8))),
    ]
    fake_rejected = 0
    for name, fn in fake_cases:
        im = base_ng.copy()
        fn(im)
        res, _ = inspector.inspect_image(im, filename=f"{name}.bmp")
        if not res.sticker.sticker_ok and res.predicted_class == "okstickermissing":
            fake_rejected += 1

    tot = rot_total + scale_total + exp_total + len(fake_cases)
    corr = rot_correct + scale_correct + exp_correct + fake_rejected
    return {
        "total_stress_images": tot,
        "total_stress_correct": corr,
        "stress_accuracy_pct": round(corr / max(tot, 1) * 100.0, 2),
        "rotation_accuracy": f"{rot_correct}/{rot_total} ({rot_correct/max(rot_total,1)*100:.2f}%)",
        "multi_scale_zoom_accuracy": f"{scale_correct}/{scale_total} ({scale_correct/max(scale_total,1)*100:.2f}%)",
        "exposure_shift_accuracy": f"{exp_correct}/{exp_total} ({exp_correct/max(exp_total,1)*100:.2f}%)",
        "fake_green_rejection": f"{fake_rejected}/{len(fake_cases)}",
    }


def run_benchmark() -> None:
    cfg = InspectionConfig()
    inspector = JaguarInspector(cfg)

    all_paths: Dict[str, List[str]] = {}
    tasks: List[Tuple[str, str]] = []
    for cls in CLASSES:
        files = sorted(glob.glob(os.path.join(DATASET_FOLDERS[cls], "*.bmp")))
        all_paths[cls] = files
        for f in files:
            tasks.append((cls, f))

    print(f"Running Green-Only Sub-Pixel + CNN Benchmark across {len(tasks)} BMP files...")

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

    print("Running Green-Only Rotation, Zoom, Exposure, and Fake-Sticker Stress Suite...")
    stress_report = run_stress_suite(inspector, all_paths)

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
        "stress_benchmark": stress_report,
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
    print("  GREEN-ONLY SUB-PIXEL + CNN BENCHMARK REPORT")
    print("=" * 76)
    print(f"1. Original 758-Image Dataset Accuracy : {correct_3cls}/{total} ({acc_3cls:.2f}%)")
    for i, c in enumerate(CLASSES):
        print(f"   - {c:18s}: {cm[i, i]}/{cm[i].sum()} ({cm[i, i]/max(cm[i].sum(),1)*100:.2f}%)")
    if misclassified:
        print(f"   Misclassified ({len(misclassified)}): {misclassified[:5]}")
    print(f"\n2. Stress Suite Accuracy               : {stress_report['total_stress_correct']}/{stress_report['total_stress_images']} ({stress_report['stress_accuracy_pct']:.2f}%)")
    print(f"   - Rotations (90/180/270)            : {stress_report['rotation_accuracy']}")
    print(f"   - Camera Distance / Zoom Shifts     : {stress_report['multi_scale_zoom_accuracy']}")
    print(f"   - Lighting / Exposure Shifts        : {stress_report['exposure_shift_accuracy']}")
    print(f"   - Fake Green Patch Rejection        : {stress_report['fake_green_rejection']}")
    print(f"\n3. Speed (8 threads)                   : median {summary['timing_ms']['median_ms']} ms/frame | wall {wall_sec:.2f}s")
    print("=" * 76)


if __name__ == "__main__":
    run_benchmark()
