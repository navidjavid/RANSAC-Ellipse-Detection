import argparse
import csv
import json
import math
import os
import time
from itertools import permutations

import cv2
import numpy as np


# ============================================================
#  Detection core (same as your working version)
# ============================================================

def extract_edge_points_canny(gray_img,
                              blur_ksize=3,
                              canny_low=40,
                              canny_high=120):
    if blur_ksize and blur_ksize > 1:
        gray_blur = cv2.GaussianBlur(gray_img, (blur_ksize, blur_ksize), 0)
    else:
        gray_blur = gray_img

    edges = cv2.Canny(gray_blur, canny_low, canny_high)
    ys, xs = np.where(edges > 0)
    pts = np.stack([xs, ys], axis=1)
    return pts, edges


def ellipse_point_distances(points, center, axes, angle_deg):
    cx, cy = center
    a, b = axes
    theta = np.deg2rad(angle_deg)

    x = points[:, 0] - cx
    y = points[:, 1] - cy

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x_p = cos_t * x + sin_t * y
    y_p = -sin_t * x + cos_t * y

    r2 = (x_p / (a + 1e-8)) ** 2 + (y_p / (b + 1e-8)) ** 2
    r = np.sqrt(r2 + 1e-8)

    d = np.abs(r - 1.0) * max(a, b)
    return d


def refine_ellipse_ls(points_inliers):
    if len(points_inliers) < 5:
        return None
    pts_cv = points_inliers.reshape(-1, 1, 2).astype(np.float32)
    try:
        (cx, cy), (MA, ma), angle_deg = cv2.fitEllipse(pts_cv)
    except cv2.error:
        return None

    a = MA / 2.0
    b = ma / 2.0
    if a < b:
        a, b = b, a
    return (cx, cy), (a, b), angle_deg


def ransac_single_ellipse(points,
                          n_iters=2000,
                          inlier_thresh=1.5,
                          min_inliers=20,
                          a_min=None,
                          a_max=None,
                          aspect_ratio_min=0.4,
                          aspect_ratio_max=1.0,
                          rng=None):
    if rng is None:
        rng = np.random.default_rng()

    n_pts = len(points)
    if n_pts < 5:
        return None, np.zeros(n_pts, dtype=bool)

    pts = points.astype(np.float32)

    best_count = 0
    best_inliers = None
    best_ellipse = None

    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=5, replace=False)
        sample = pts[idx].reshape(-1, 1, 2)

        try:
            (cx, cy), (MA, ma), angle_deg = cv2.fitEllipse(sample)
        except cv2.error:
            continue

        a = MA / 2.0
        b = ma / 2.0
        if a < b:
            a, b = b, a

        if a_min is not None and a < a_min:
            continue
        if a_max is not None and a > a_max:
            continue

        aspect = b / (a + 1e-8)
        if not (aspect_ratio_min <= aspect <= aspect_ratio_max):
            continue

        d = ellipse_point_distances(pts, (cx, cy), (a, b), angle_deg)
        inliers = d < inlier_thresh
        count = int(np.count_nonzero(inliers))

        if count > best_count and count >= min_inliers:
            best_count = count
            best_inliers = inliers
            best_ellipse = ((cx, cy), (a, b), angle_deg)

    if best_ellipse is None:
        return None, np.zeros(n_pts, dtype=bool)

    (cx, cy), (a, b), angle = best_ellipse

    refined = refine_ellipse_ls(pts[best_inliers])
    if refined is not None:
        (cx, cy), (a, b), angle = refined

    d = ellipse_point_distances(pts, (cx, cy), (a, b), angle)
    tight_thresh = inlier_thresh * 0.6
    tight_inliers = d < tight_thresh
    if np.count_nonzero(tight_inliers) >= 5:
        refined2 = refine_ellipse_ls(pts[tight_inliers])
        if refined2 is not None:
            (cx, cy), (a, b), angle = refined2
            best_inliers = tight_inliers

    best_ellipse = ((cx, cy), (a, b), angle)
    return best_ellipse, best_inliers


def centers_too_close(e1, e2, center_tol=1.0):
    (c1, _, _) = e1
    (c2, _, _) = e2
    cx1, cy1 = c1
    cx2, cy2 = c2
    d = math.hypot(cx1 - cx2, cy1 - cy2)
    return d < center_tol


def detect_multiple_ellipses_ransac(points,
                                    max_ellipses=3,
                                    n_iters=2000,
                                    inlier_thresh=1.5,
                                    min_inliers=20,
                                    a_min=None,
                                    a_max=None,
                                    aspect_ratio_min=0.4,
                                    aspect_ratio_max=1.0,
                                    random_seed=0):
    rng = np.random.default_rng(random_seed)
    remaining = points.copy()
    all_ellipses = []

    for _ in range(max_ellipses):
        if len(remaining) < min_inliers:
            break

        ellipse, inliers = ransac_single_ellipse(
            remaining,
            n_iters=n_iters,
            inlier_thresh=inlier_thresh,
            min_inliers=min_inliers,
            a_min=a_min,
            a_max=a_max,
            aspect_ratio_min=aspect_ratio_min,
            aspect_ratio_max=aspect_ratio_max,
            rng=rng,
        )

        if ellipse is None:
            break

        is_dup = False
        for prev in all_ellipses:
            if centers_too_close(ellipse, prev, center_tol=1.0):
                is_dup = True
                break

        if is_dup:
            remaining = remaining[~inliers]
            continue

        all_ellipses.append(ellipse)
        remaining = remaining[~inliers]

    return all_ellipses


def angle_diff_deg(a_deg, b_deg):
    d = abs(a_deg - b_deg) % 180.0
    return min(d, 180.0 - d)


def match_ellipses_bruteforce(gt_list, det_list):
    n_gt = len(gt_list)
    n_det = len(det_list)
    if n_gt == 0 or n_det == 0:
        return []

    n = min(n_gt, n_det)
    gt_indices = list(range(n_gt))
    det_indices = list(range(n_det))

    best_perm = None
    best_cost = None

    for perm in permutations(det_indices, n):
        cost = 0.0
        for k in range(n):
            gi = gt_indices[k]
            dj = perm[k]
            gx, gy = gt_list[gi]["cx"], gt_list[gi]["cy"]
            dx, dy = det_list[dj]["cx"], det_list[dj]["cy"]
            cost += math.hypot(gx - dx, gy - dy)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_perm = perm

    matches = []
    for k in range(n):
        gi = gt_indices[k]
        dj = best_perm[k]
        matches.append((gi, dj))
    return matches


# ============================================================
#  Evaluation for one param set on a subset of images
# ============================================================

def evaluate_on_subset(ann_subset,
                       images_dir,
                       image_pattern,
                       space_size,
                       params):
    """
    params: dict with keys:
      A_MIN, A_MAX, ASPECT_MIN, ASPECT_MAX,
      iters, inlier_thresh, min_inliers, max_ellipses,
      canny_low, canny_high
    """
    total_center_err = 0.0
    total_a_err = 0.0
    total_b_err = 0.0
    total_angle_err = 0.0
    total_pairs = 0

    for entry in ann_subset:
        image_id = entry["image_id"]
        ellipses_gt = entry.get("ellipses", [])
        if not ellipses_gt:
            continue

        filename = image_pattern.format(image_id=image_id)
        img_path = os.path.join(images_dir, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        H, W = img.shape[:2]
        scale_x = W / float(space_size)
        scale_y = H / float(space_size)

        pts, edges = extract_edge_points_canny(
            img,
            blur_ksize=3,
            canny_low=params["canny_low"],
            canny_high=params["canny_high"],
        )

        det_ellipses_raw = detect_multiple_ellipses_ransac(
            pts,
            max_ellipses=params["max_ellipses"],
            n_iters=params["iters"],
            inlier_thresh=params["inlier_thresh"],
            min_inliers=params["min_inliers"],
            a_min=params["A_MIN"],
            a_max=params["A_MAX"],
            aspect_ratio_min=params["ASPECT_MIN"],
            aspect_ratio_max=params["ASPECT_MAX"],
            random_seed=0,
        )

        gt_list = []
        for e in ellipses_gt:
            cx = e["center_x"] * scale_x
            cy = e["center_y"] * scale_y
            a = e["semi_major_axis"] * scale_x
            b = e["semi_minor_axis"] * scale_y
            if a < b:
                a, b = b, a
            angle_deg = math.degrees(e["orientation_angle_rad"])
            gt_list.append({
                "cx": cx,
                "cy": cy,
                "a": a,
                "b": b,
                "angle_deg": angle_deg,
                "type": e.get("type", ""),
                "ellipse_id": e.get("ellipse_id", -1),
            })

        det_list = []
        for idx, (center, axes, angle_deg) in enumerate(det_ellipses_raw):
            cx, cy = center
            a, b = axes
            det_list.append({
                "cx": float(cx),
                "cy": float(cy),
                "a": float(a),
                "b": float(b),
                "angle_deg": float(angle_deg),
                "det_index": idx,
            })

        matches = match_ellipses_bruteforce(gt_list, det_list)

        for (gi, dj) in matches:
            gt = gt_list[gi]
            det = det_list[dj]

            cx_err = math.hypot(gt["cx"] - det["cx"], gt["cy"] - det["cy"])
            a_err = abs(gt["a"] - det["a"])
            b_err = abs(gt["b"] - det["b"])
            ang_err = angle_diff_deg(gt["angle_deg"], det["angle_deg"])

            total_center_err += cx_err
            total_a_err += a_err
            total_b_err += b_err
            total_angle_err += ang_err
            total_pairs += 1

    if total_pairs == 0:
        return None

    return {
        "pairs": total_pairs,
        "center_err": total_center_err / total_pairs,
        "a_err": total_a_err / total_pairs,
        "b_err": total_b_err / total_pairs,
        "angle_err": total_angle_err / total_pairs,
    }


# ============================================================
#  Sequential tuning
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Sequential tuning of RANSAC parameters on first N images"
    )
    parser.add_argument("--images-dir", required=True,
                        help="Directory with images")
    parser.add_argument("--annotations", required=True,
                        help="JSON annotations file")
    parser.add_argument("--image-pattern", default="id_{image_id}.png",
                        help="Filename pattern, e.g. 'id_{image_id}.png'")
    parser.add_argument("--space-size", type=int, default=100,
                        help="Logical grid size in JSON (default 100)")
    parser.add_argument("--max-images", type=int, default=100,
                        help="Use only the first N annotated images")
    parser.add_argument("--output-csv", default="sequential_tuning_best.csv",
                        help="CSV file to save best value per parameter")
    args = parser.parse_args()

    # Load annotations
    with open(args.annotations, "r") as f:
        root = json.load(f)
        ann_all = root["annotations"]

    ann_subset = ann_all[:args.max_images]

    # ---- Initial parameter values (baseline) ----
    current = {
        "A_MIN": 6.3,
        "A_MAX": 10.0,
        "ASPECT_MIN": 0.1,
        "ASPECT_MAX": 0.82,
        "iters": 5540,
        "inlier_thresh": 3,
        "min_inliers": 20,
        "max_ellipses": 3,
        "canny_low": 30,
        "canny_high": 120,
    }

    # ---- Candidate values for each parameter (EDIT these) ----
    param_candidates = {
        "A_MIN":       [6.3, 7],
        "A_MAX":       [10, 11],
        "ASPECT_MIN":  [0.10],
        "ASPECT_MAX":  [0.82],
        "iters":       [5540],
        "inlier_thresh": [3],
        "canny_low":   [30],
        "canny_high":  [120],
    }

    # Tuning order
    tune_order = [
        "A_MIN",
        "A_MAX",
        "ASPECT_MIN",
        "ASPECT_MAX",
        "iters",
        "inlier_thresh",
        "canny_low",
        "canny_high",
    ]

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    out_f = open(args.output_csv, "w", newline="")
    writer = csv.writer(out_f)
    writer.writerow([
        "param_name",
        "best_value",
        "pairs",
        "mean_center_err",
        "mean_a_err",
        "mean_b_err",
        "mean_angle_err",
    ])

    print(f"Using first {len(ann_subset)} images for tuning.")

    for pname in tune_order:
        candidates = param_candidates[pname]
        print(f"\n=== Tuning {pname} ===")
        best_val = None
        best_metrics = None

        for val in candidates:
            trial_params = current.copy()
            trial_params[pname] = val

            metrics = evaluate_on_subset(
                ann_subset=ann_subset,
                images_dir=args.images_dir,
                image_pattern=args.image_pattern,
                space_size=args.space_size,
                params=trial_params,
            )

            if metrics is None:
                print(f"  value={val}: no pairs evaluated, skipping")
                continue

            print(
                f"  value={val}: "
                f"center={metrics['center_err']:.3f}, "
                f"a={metrics['a_err']:.3f}, "
                f"b={metrics['b_err']:.3f}, "
                f"angle={metrics['angle_err']:.1f}, "
                f"pairs={metrics['pairs']}"
            )

            if best_metrics is None or metrics["center_err"] < best_metrics["center_err"]:
                best_val = val
                best_metrics = metrics

        if best_val is None:
            print(f"No valid candidate found for {pname}, keeping current value {current[pname]}")
            best_val = current[pname]
            best_metrics = {
                "pairs": 0,
                "center_err": float("nan"),
                "a_err": float("nan"),
                "b_err": float("nan"),
                "angle_err": float("nan"),
            }
        else:
            current[pname] = best_val

        writer.writerow([
            pname,
            best_val,
            best_metrics["pairs"],
            f"{best_metrics['center_err']:.4f}",
            f"{best_metrics['a_err']:.4f}",
            f"{best_metrics['b_err']:.4f}",
            f"{best_metrics['angle_err']:.4f}",
        ])
        out_f.flush()

        print(
            f"--> Best {pname} = {best_val} "
            f"(center_err={best_metrics['center_err']:.3f}, pairs={best_metrics['pairs']})"
        )

    out_f.close()

    print("\nFinal tuned parameters:")
    for k, v in current.items():
        print(f"  {k} = {v}")

    print(f"\nBest values per parameter saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
