"""
758-Image Accuracy & Latency Benchmark Suite for Jaguar Land Rover AOI Pipeline.

Evaluates JaguarInspector across all 758 Baumer VCXU-32C BMP images:
  - OK               : 240 images (C:/jaguar/OK/VCXU-32C)
  - okstickermissing : 318 images (C:/jaguar/NOTOKAY/okstickermissing/VCXU-32C)
  - holeundersize    : 200 images (C:/jaguar/NOTOKAY/holeundersize/VCXU-32C)

Outputs:
  - C:/jaguar/benchmark_results.csv
  - C:/jaguar/benchmark_summary.json
  - C:/jaguar/results_samples/ (annotated overlays + 758-image decision boundary plot)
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


CLASSES = ["OK", "okstickermissing", "holeundersize"]
DATASET_FOLDERS: Dict[str, str] = {
    "OK": r"C:\jaguar\OK\VCXU-32C",
    "okstickermissing": r"C:\jaguar\NOTOKAY\okstickermissing\VCXU-32C",
    "holeundersize": r"C:\jaguar\NOTOKAY\holeundersize\VCXU-32C",
}


def render_decision_plot(
    records: List[Tuple[str, str, InspectionResult]],
    cfg: InspectionConfig,
    out_path: str,
) -> None:
    """Render a clean 2D scatter plot (EllipseStd vs P99Burr) for all 758 images using OpenCV."""
    W, H = 1100, 760
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)

    ml, mr, mt, mb = 110, 60, 85, 95
    pw, ph = W - ml - mr, H - mt - mb

    x_min, x_max = 0.5, 4.2   # EllipseStd (px)
    y_min, y_max = 1.5, 18.0  # P99Burr (px)

    def to_px(xv: float, yv: float) -> Tuple[int, int]:
        px = int(round(ml + (xv - x_min) / (x_max - x_min) * pw))
        py = int(round(mt + ph - (yv - y_min) / (y_max - y_min) * ph))
        return max(ml, min(ml + pw, px)), max(mt, min(mt + ph, py))

    # Shade PASS bore region (bottom-left of thresholds)
    tx, ty = to_px(cfg.max_ellipse_std_px, cfg.max_p99_burr_px)
    cv2.rectangle(canvas, (ml, ty), (tx, mt + ph), (228, 246, 228), -1)

    # Grid lines & ticks
    for xv in np.arange(0.5, 4.21, 0.5):
        gx, _ = to_px(float(xv), y_min)
        cv2.line(canvas, (gx, mt), (gx, mt + ph), (220, 220, 220), 1)
        cv2.putText(
            canvas,
            f"{xv:.1f}",
            (gx - 16, mt + ph + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )

    for yv in range(2, 19, 2):
        _, gy = to_px(x_min, float(yv))
        cv2.line(canvas, (ml, gy), (ml + pw, gy), (220, 220, 220), 1)
        cv2.putText(
            canvas,
            f"{yv}",
            (ml - 42, gy + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )

    # Threshold lines
    cv2.line(canvas, (tx, mt), (tx, mt + ph), (0, 0, 210), 2, cv2.LINE_AA)
    cv2.line(canvas, (ml, ty), (ml + pw, ty), (0, 0, 210), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"EllipseStd <= {cfg.max_ellipse_std_px:.2f} px",
        (tx + 8, mt + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 190),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"P99Burr <= {cfg.max_p99_burr_px:.2f} px",
        (ml + 12, ty - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 190),
        2,
        cv2.LINE_AA,
    )

    # Plot points
    colors = {
        "OK": (30, 165, 30),               # Green
        "okstickermissing": (0, 140, 240), # Orange
        "holeundersize": (20, 20, 220),    # Red
    }
    for gt_cls, _, res in records:
        if not res.hole.detected:
            continue
        px, py = to_px(res.hole.ellipse_std_px, res.hole.p99_burr_px)
        cv2.circle(canvas, (px, py), 4, colors[gt_cls], -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 4, (30, 30, 30), 1, cv2.LINE_AA)

    # Axes border
    cv2.rectangle(canvas, (ml, mt), (ml + pw, mt + ph), (50, 50, 50), 2)

    # Titles & Labels
    cv2.putText(
        canvas,
        "Jaguar AOI — Bore Geometry Separation Across All 758 Images",
        (ml, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Perspective-Compensated Rim Roughness: EllipseStd (px)",
        (ml + pw // 2 - 230, H - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )

    # Vertical Y-axis title via rotated strip
    y_lbl = np.full((42, 420, 3), 248, dtype=np.uint8)
    cv2.putText(
        y_lbl,
        "99th-Pct Inward Burr Depth: P99Burr (px)",
        (5, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    y_lbl_rot = cv2.rotate(y_lbl, cv2.ROTATE_90_COUNTERCLOCKWISE)
    yh, yw = y_lbl_rot.shape[:2]
    y0 = mt + (ph - yh) // 2
    canvas[y0 : y0 + yh, 16 : 16 + yw] = y_lbl_rot

    # Legend box (top-left inside plot — empty quadrant, zero point overlap)
    lx, ly = ml + 18, mt + 16
    cv2.rectangle(canvas, (lx, ly), (lx + 320, ly + 112), (255, 255, 255), -1)
    cv2.rectangle(canvas, (lx, ly), (lx + 320, ly + 112), (120, 120, 120), 1)
    legend_items = [
        ("OK (n=240, Sticker=YES)", colors["OK"]),
        ("okstickermissing (n=318, Sticker=NO)", colors["okstickermissing"]),
        ("holeundersize (n=200, Burr Defect)", colors["holeundersize"]),
    ]
    for idx, (label, col) in enumerate(legend_items):
        cy = ly + 26 + idx * 32
        cv2.circle(canvas, (lx + 18, cy - 5), 6, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (lx + 18, cy - 5), 6, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (lx + 34, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(out_path, canvas)


def run_benchmark() -> None:
    cfg = InspectionConfig()
    inspector = JaguarInspector(cfg)

    tasks: List[Tuple[str, str]] = []
    for cls in CLASSES:
        folder = DATASET_FOLDERS[cls]
        files = sorted(glob.glob(os.path.join(folder, "*.bmp")))
        for f in files:
            tasks.append((cls, f))

    print(f"Starting 758-image AOI benchmark across {len(tasks)} BMP files...")

    def worker(item: Tuple[str, str]) -> Tuple[str, str, InspectionResult]:
        gt_cls, path = item
        res, _ = inspector.inspect_path(path, return_overlay=False)
        return (gt_cls, path, res)

    t_wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(worker, tasks))
    wall_sec = time.perf_counter() - t_wall_start

    # Confusion Matrix: rows = ground truth, cols = predicted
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
                    "path": path,
                    "ground_truth": gt_cls,
                    "predicted": res.predicted_class,
                    "reason": res.reason,
                    "ellipse_std_px": res.hole.ellipse_std_px,
                    "p99_burr_px": res.hole.p99_burr_px,
                    "sticker_area_px": res.sticker.area_px,
                }
            )

    total = len(records)
    correct_3cls = int(np.trace(cm))
    acc_3cls = correct_3cls / total * 100.0

    # Binary OK vs NOTOKAY metrics
    binary_correct = sum(
        1
        for gt_cls, _, res in records
        if ((gt_cls == "OK") == (res.status == "OK"))
    )
    false_accepts = sum(
        1 for gt_cls, _, res in records if gt_cls != "OK" and res.status == "OK"
    )
    false_rejects = sum(
        1 for gt_cls, _, res in records if gt_cls == "OK" and res.status != "OK"
    )

    # Per-class precision, recall, F1
    per_class_metrics = {}
    for i, c in enumerate(CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_metrics[c] = {
            "support": int(cm[i, :].sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec * 100.0, 2),
            "recall": round(rec * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
        }

    # Inference timing statistics (pure algorithm time per image, excluding BMP disk read)
    inf_times = np.array([r[2].inference_ms for r in records])

    # Export full CSV report
    csv_path = r"C:\jaguar\benchmark_results.csv"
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
                "hole_detected",
                "hole_ok",
                "eq_diam_px",
                "ellipse_major_px",
                "ellipse_minor_px",
                "inscribed_pin_diam_px",
                "pin_to_minor_ratio",
                "ellipse_std_px",
                "p99_burr_px",
                "max_burr_px",
                "solidity",
                "hull_defect_area_px",
                "sticker_detected",
                "sticker_ok",
                "sticker_area_px",
                "sticker_aspect_ratio",
            ]
        )
        for gt_cls, path, res in records:
            writer.writerow(
                [
                    res.filename,
                    gt_cls,
                    res.predicted_class,
                    res.status,
                    gt_cls == res.predicted_class,
                    res.inference_ms,
                    res.hole.detected,
                    res.hole.hole_ok,
                    res.hole.eq_diam_px,
                    res.hole.ellipse_major_px,
                    res.hole.ellipse_minor_px,
                    res.hole.inscribed_pin_diam_px,
                    res.hole.pin_to_minor_ratio,
                    res.hole.ellipse_std_px,
                    res.hole.p99_burr_px,
                    res.hole.max_burr_px,
                    res.hole.solidity,
                    res.hole.hull_defect_area_px,
                    res.sticker.detected,
                    res.sticker.sticker_ok,
                    res.sticker.area_px,
                    res.sticker.aspect_ratio,
                ]
            )

    # Feature distribution stats per class
    feature_stats = {}
    for cls in CLASSES:
        sub = [r[2] for r in records if r[0] == cls]
        estd = np.array([s.hole.ellipse_std_px for s in sub])
        p99b = np.array([s.hole.p99_burr_px for s in sub])
        pin_r = np.array([s.hole.pin_to_minor_ratio for s in sub])
        st_a = np.array([s.sticker.area_px for s in sub])
        feature_stats[cls] = {
            "ellipse_std_px": {
                "min": round(float(estd.min()), 3),
                "median": round(float(np.median(estd)), 3),
                "max": round(float(estd.max()), 3),
            },
            "p99_burr_px": {
                "min": round(float(p99b.min()), 3),
                "median": round(float(np.median(p99b)), 3),
                "max": round(float(p99b.max()), 3),
            },
            "pin_to_minor_ratio": {
                "min": round(float(pin_r.min()), 4),
                "median": round(float(np.median(pin_r)), 4),
                "max": round(float(pin_r.max()), 4),
            },
            "sticker_area_px": {
                "min": round(float(st_a.min()), 0),
                "median": round(float(np.median(st_a)), 0),
                "max": round(float(st_a.max()), 0),
            },
        }

    # Generate visual sample overlays & decision boundary chart
    samples_dir = r"C:\jaguar\results_samples"
    os.makedirs(samples_dir, exist_ok=True)

    render_decision_plot(
        records, cfg, os.path.join(samples_dir, "decision_boundary_758.png")
    )

    # Save representative + boundary overlays for each class
    for cls in CLASSES:
        cls_recs = [r for r in records if r[0] == cls]
        picks = [
            ("first", cls_recs[0]),
            ("mid", cls_recs[len(cls_recs) // 2]),
        ]
        if cls in ("OK", "okstickermissing"):
            # Tightest good-hole boundary case (highest EllipseStd)
            worst_good = max(cls_recs, key=lambda r: r[2].hole.ellipse_std_px)
            picks.append(("boundary_max_roughness", worst_good))
        else:
            # Mildest defect boundary case (lowest EllipseStd) & severest burr case
            mildest_def = min(cls_recs, key=lambda r: r[2].hole.ellipse_std_px)
            severest_def = max(cls_recs, key=lambda r: r[2].hole.max_burr_px)
            picks.append(("boundary_mildest_burr", mildest_def))
            picks.append(("severest_burr", severest_def))

        for tag, (_, path, _) in picks:
            res_ov, vis = inspector.inspect_path(path, return_overlay=True)
            out_img = os.path.join(
                samples_dir,
                f"{cls}_{tag}_{os.path.splitext(res_ov.filename)[0]}.jpg",
            )
            cv2.imwrite(out_img, vis, [cv2.IMWRITE_JPEG_QUALITY, 94])

    summary = {
        "total_images": total,
        "classes": CLASSES,
        "three_class_accuracy_pct": round(acc_3cls, 4),
        "three_class_correct": correct_3cls,
        "binary_ok_notokay_accuracy_pct": round(binary_correct / total * 100.0, 4),
        "false_accepts_escapes": false_accepts,
        "false_rejects": false_rejects,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class_metrics,
        "feature_stats": feature_stats,
        "thresholds": {
            "max_ellipse_std_px": cfg.max_ellipse_std_px,
            "max_p99_burr_px": cfg.max_p99_burr_px,
            "min_sticker_area_px": cfg.min_sticker_area_px,
        },
        "timing": {
            "algorithm_mean_ms": round(float(inf_times.mean()), 2),
            "algorithm_median_ms": round(float(np.median(inf_times)), 2),
            "algorithm_p95_ms": round(float(np.percentile(inf_times, 95)), 2),
            "total_wall_seconds_12_threads": round(wall_sec, 2),
            "effective_wall_ms_per_image": round(wall_sec * 1000.0 / total, 2),
        },
        "misclassified_files": misclassified,
    }

    json_path = r"C:\jaguar\benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print formatted console summary
    print("\n" + "=" * 74)
    print("  JAGUAR LAND ROVER AOI — 758-IMAGE BENCHMARK REPORT")
    print("=" * 74)
    print(f"Total Images Evaluated     : {total}")
    print(f"3-Class Accuracy           : {correct_3cls}/{total} ({acc_3cls:.2f}%)")
    print(
        f"Binary OK/NOTOKAY Accuracy : {binary_correct}/{total} ({binary_correct/total*100:.2f}%)"
    )
    print(f"Defect Escapes (False OK)  : {false_accepts}")
    print(f"False Rejects  (False NG)  : {false_rejects}")
    print(
        f"Pure OpenCV Inference Time : median {np.median(inf_times):.2f} ms/frame "
        f"(mean {inf_times.mean():.2f} ms, p95 {np.percentile(inf_times,95):.2f} ms)"
    )
    print(
        f"758-Image Wall Time (12T)  : {wall_sec:.2f} s ({wall_sec*1000/total:.1f} ms/img incl. 9.4MB BMP disk I/O)"
    )
    print("\nConfusion Matrix (Rows = Ground Truth, Cols = Predicted):")
    header = f"{'Ground Truth':20s} | " + " | ".join(f"{c:>16s}" for c in CLASSES)
    print(header)
    print("-" * len(header))
    for i, c in enumerate(CLASSES):
        row_str = " | ".join(f"{cm[i, j]:16d}" for j in range(3))
        print(f"{c:20s} | {row_str}")

    print("\nPer-Class Precision / Recall / F1:")
    for c in CLASSES:
        m = per_class_metrics[c]
        print(
            f"  {c:18s} (n={m['support']:3d}) -> "
            f"Precision: {m['precision']:6.2f}% | Recall: {m['recall']:6.2f}% | F1: {m['f1']:6.2f}%"
        )

    print("\nFeature Distributions by Class:")
    for c in CLASSES:
        fs = feature_stats[c]
        print(
            f"  {c:18s} | EllStd: [{fs['ellipse_std_px']['min']:.3f}, med {fs['ellipse_std_px']['median']:.3f}, {fs['ellipse_std_px']['max']:.3f}] px "
            f"| P99Burr: [{fs['p99_burr_px']['min']:.2f}, med {fs['p99_burr_px']['median']:.2f}, {fs['p99_burr_px']['max']:.2f}] px "
            f"| PinRatio: med {fs['pin_to_minor_ratio']['median']:.4f} "
            f"| Sticker: med {fs['sticker_area_px']['median']:.0f} px2"
        )
    print(f"\nSaved CSV report      : {csv_path}")
    print(f"Saved JSON summary    : {json_path}")
    print(f"Saved visual overlays : {samples_dir}")
    print("=" * 74)


if __name__ == "__main__":
    run_benchmark()
