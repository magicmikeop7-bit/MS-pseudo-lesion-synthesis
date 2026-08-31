import argparse
import csv
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


def load_mask(path, threshold):
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    return (arr > threshold).astype(np.uint8)


def connected_components(mask):
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []

    for y0 in range(h):
        for x0 in range(w):
            if mask[y0, x0] == 0 or seen[y0, x0]:
                continue

            q = deque([(y0, x0)])
            seen[y0, x0] = True
            ys = []
            xs = []

            while q:
                y, x = q.popleft()
                ys.append(y)
                xs.append(x)

                for ny in (y - 1, y, y + 1):
                    for nx in (x - 1, x, x + 1):
                        if ny == y and nx == x:
                            continue
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((ny, nx))

            comps.append((np.asarray(ys), np.asarray(xs)))

    return comps


def component_stats(mask, min_pixels):
    h, w = mask.shape
    image_area = float(h * w)
    total_pixels = int(mask.sum())
    comps = connected_components(mask)

    rows = []
    for ys, xs in comps:
        area_px = int(len(xs))
        if area_px < min_pixels:
            continue

        bbox_h = int(ys.max() - ys.min() + 1)
        bbox_w = int(xs.max() - xs.min() + 1)
        bbox_area = float(bbox_h * bbox_w)
        aspect = max(bbox_h, bbox_w) / (min(bbox_h, bbox_w) + 1e-8)
        extent = area_px / (bbox_area + 1e-8)

        coords = np.stack([ys, xs], axis=1).astype(np.float32)
        if coords.shape[0] >= 3:
            cov = np.cov(coords, rowvar=False)
            eigvals = np.linalg.eigvalsh(cov)
            elongation = math.sqrt(float(eigvals[-1] + 1e-8) / float(eigvals[0] + 1e-8))
        else:
            elongation = 1.0

        comp_mask = np.zeros_like(mask, dtype=np.uint8)
        comp_mask[ys, xs] = 1
        padded = np.pad(comp_mask, 1)
        center = padded[1:-1, 1:-1]
        eroded = (
            center
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        perimeter_px = int(area_px - eroded.sum())

        rows.append(
            {
                "component_pixels": area_px,
                "component_area": area_px / image_area,
                "bbox_aspect": aspect,
                "extent": extent,
                "elongation": elongation,
                "perimeter_area": perimeter_px / (area_px + 1e-8),
            }
        )

    if not rows:
        return {
            "area_total": total_pixels / image_area,
            "component_count": 0,
            "largest_component_area": 0.0,
            "mean_component_area": 0.0,
            "mean_bbox_aspect": 0.0,
            "mean_extent": 0.0,
            "mean_elongation": 0.0,
            "mean_perimeter_area": 0.0,
        }

    return {
        "area_total": total_pixels / image_area,
        "component_count": len(rows),
        "largest_component_area": max(r["component_area"] for r in rows),
        "mean_component_area": float(np.mean([r["component_area"] for r in rows])),
        "mean_bbox_aspect": float(np.mean([r["bbox_aspect"] for r in rows])),
        "mean_extent": float(np.mean([r["extent"] for r in rows])),
        "mean_elongation": float(np.mean([r["elongation"] for r in rows])),
        "mean_perimeter_area": float(np.mean([r["perimeter_area"] for r in rows])),
    }


def analyze_dir(mask_dir, pattern, label, threshold, min_pixels, limit):
    paths = sorted(Path(mask_dir).glob(pattern))
    if limit is not None:
        paths = paths[:limit]

    rows = []
    for path in paths:
        mask = load_mask(path, threshold)
        row = component_stats(mask, min_pixels)
        row["set"] = label
        row["file"] = path.name
        rows.append(row)

    return rows


def summarize(rows, label):
    keys = [
        "area_total",
        "component_count",
        "largest_component_area",
        "mean_component_area",
        "mean_bbox_aspect",
        "mean_extent",
        "mean_elongation",
        "mean_perimeter_area",
    ]

    print(f"\n[{label}] n={len(rows)}")
    if not rows:
        print("No files matched.")
        return

    for key in keys:
        vals = np.asarray([row[key] for row in rows], dtype=np.float32)
        print(
            f"{key}: mean={vals.mean():.6f}, "
            f"p10={np.percentile(vals, 10):.6f}, "
            f"p50={np.percentile(vals, 50):.6f}, "
            f"p90={np.percentile(vals, 90):.6f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-dir", required=True)
    parser.add_argument("--fake-dir", required=True)
    parser.add_argument("--real-glob", default="*.png")
    parser.add_argument("--fake-glob", default="*_gen_mask_pure.png")
    parser.add_argument("--threshold", type=float, default=127.0)
    parser.add_argument("--min-pixels", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="mask_shape_stats.csv")
    args = parser.parse_args()

    real_rows = analyze_dir(args.real_dir, args.real_glob, "real", args.threshold, args.min_pixels, args.limit)
    fake_rows = analyze_dir(args.fake_dir, args.fake_glob, "fake", args.threshold, args.min_pixels, args.limit)

    summarize(real_rows, "real")
    summarize(fake_rows, "fake")

    rows = real_rows + fake_rows
    if rows:
        fieldnames = list(rows[0].keys())
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
