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
#  Basic helpers
# ============================================================

def extract_edge_points_canny(gray_img,
                              blur_ksize=3,
                              canny_low=40,
                              canny_high=120):
    """
    gray_img: uint8 grayscale image.
    Returns:
      points: (N,2) array of (x,y) edge coordinates
      edges:  edge image
    """
    if blur_ksize and blur_ksize > 1:
        gray_blur = cv2.GaussianBlur(gray_img, (blur_ksize, blur_ksize), 0)
    else:
        gray_blur = gray_img

    edges = cv2.Canny(gray_blur, canny_low, canny_high)
    ys, xs = np.where(edges > 0)
    pts = np.stack([xs, ys], axis=1)  # (x, y)
    return pts, edges


def ellipse_point_distances(points, center, axes, angle_deg):
    """
    Approximate distance of each point to an ellipse.

    points: (N, 2)
    center: (cx, cy)
    axes:   (a, b) semi-axes
    angle_deg: rotation angle in degrees
    """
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
    """
    Refine ellipse parameters using cv2.fitEllipse on all inliers.
    Returns (center, (a,b), angle_deg) or None.
    """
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


# ============================================================
#  RANSAC detector with center-only duplicate suppression
# ============================================================

def ransac_single_ellipse(points,
                          n_iters=5540,
                          inlier_thresh=3,
                          min_inliers=20,
                          a_min=6.3,
                          a_max=10,
                          aspect_ratio_min=0.1,
                          aspect_ratio_max=0.82,
                          rng=None):
    """
    Detect one ellipse with RANSAC.
    Returns:
      best_ellipse: (center, (a,b), angle_deg) or None
      inlier_mask:  boolean mask over 'points'
    """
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

        # Geometric constraints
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

    # --- multi-step refinement ---
    (cx, cy), (a, b), angle = best_ellipse

    # First refinement on all inliers
    refined = refine_ellipse_ls(pts[best_inliers])
    if refined is not None:
        (cx, cy), (a, b), angle = refined

    # Tighten inliers and refine again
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
    """
    Duplicate check ONLY based on center distance.
    e*: ((cx, cy), (a, b), angle_deg)
    """
    (c1, _, _) = e1
    (c2, _, _) = e2
    cx1, cy1 = c1
    cx2, cy2 = c2
    d = math.hypot(cx1 - cx2, cy1 - cy2)
    return d < center_tol


def detect_multiple_ellipses_ransac(points,
                                    max_ellipses=3,
                                    n_iters=5540,
                                    inlier_thresh=3,
                                    min_inliers=20,
                                    a_min=6.3,
                                    a_max=10,
                                    aspect_ratio_min=0.1,
                                    aspect_ratio_max=0.82,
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

        # Center-only duplicate suppression
        is_dup = False
        for prev in all_ellipses:
            if centers_too_close(ellipse, prev, center_tol=1.0):
                is_dup = True
                break

        if is_dup:
            # Don't add this ellipse, but still remove its inliers
            remaining = remaining[~inliers]
            continue

        # Unique ellipse → keep it and remove inliers
        all_ellipses.append(ellipse)
        remaining = remaining[~inliers]

    return all_ellipses


# ============================================================
#  Matching + error computation
# ============================================================

def angle_diff_deg(a_deg, b_deg):
    """
    Smallest absolute difference between two angles in degrees for ellipses (mod 180).
    """
    d = abs(a_deg - b_deg) % 180.0
    return min(d, 180.0 - d)


def match_ellipses_bruteforce(gt_list, det_list):
    """
    Match GT and detected ellipses by minimizing total center distance.
    gt_list:  list of GT ellipses (dicts with cx, cy, a, b, angle_deg)
    det_list: list of detected ellipses (same keys)
    Returns:
      list of (gt_idx, det_idx) pairs
    """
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
#  Main evaluation loop
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RANSAC ellipse detection vs JSON ground truth."
    )
    parser.add_argument("--images-dir", required=True,
                        help="Directory with images (e.g., id_XXX.png)")
    parser.add_argument("--annotations", required=True,
                        help="JSON file with ground-truth ellipses")
    parser.add_argument("--output-csv", required=True,
                        help="Path to save per-ellipse error CSV")

    # detection parameters
    parser.add_argument("--max-ellipses", type=int, default=3,
                        help="Max ellipses to detect per image")
    parser.add_argument("--iters", type=int, default=5540,
                        help="RANSAC iterations per ellipse")
    parser.add_argument("--inlier-thresh", type=float, default=1.2,
                        help="Inlier distance threshold in pixels")
    parser.add_argument("--min-inliers", type=int, default=20,
                        help="Minimum inliers to accept an ellipse")
    parser.add_argument("--canny-low", type=int, default=30,
                        help="Canny low threshold")
    parser.add_argument("--canny-high", type=int, default=120,
                        help="Canny high threshold")
    parser.add_argument("--image-pattern", default="id_{image_id}.png",
                        help="Filename pattern, e.g. 'id_{image_id}.png' or '{image_id}.png'")
    parser.add_argument("--space-size", type=int, default=100,
                        help="Logical simulation grid size used in JSON (default 100)")

    args = parser.parse_args()

    # Hard-coded geometry constraints
    A_MIN = 6.3
    A_MAX = 10
    ASPECT_MIN = 0.1
    ASPECT_MAX = 0.82

    # Load annotations JSON
    with open(args.annotations, "r") as f:
        root = json.load(f)
        ann_data = root["annotations"]

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    csv_file = open(args.output_csv, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow([
        "image_id",
        "gt_ellipse_id",
        "det_index",
        "gt_type",
        "center_error",
        "a_error",
        "b_error",
        "angle_error_deg",
        "gt_center_x",
        "gt_center_y",
        "gt_a",
        "gt_b",
        "gt_angle_deg",
        "det_center_x",
        "det_center_y",
        "det_a",
        "det_b",
        "det_angle_deg",
    ])

    total_center_err = 0.0
    total_a_err = 0.0
    total_b_err = 0.0
    total_angle_err = 0.0
    total_pairs = 0

    start_time = time.perf_counter()

    for entry in ann_data:
        image_id = entry["image_id"]
        ellipses_gt = entry.get("ellipses", [])

        if not ellipses_gt:
            continue

        # build filename
        filename = args.image_pattern.format(image_id=image_id)
        img_path = os.path.join(args.images_dir, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARN] Could not load image for id {image_id}: {img_path}")
            continue

        H, W = img.shape[:2]
        scale_x = W / float(args.space_size)
        scale_y = H / float(args.space_size)

        # edge extraction
        pts, edges = extract_edge_points_canny(
            img,
            blur_ksize=3,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
        )

        # detection
        det_ellipses_raw = detect_multiple_ellipses_ransac(
            pts,
            max_ellipses=args.max_ellipses,
            n_iters=args.iters,
            inlier_thresh=args.inlier_thresh,
            min_inliers=args.min_inliers,
            a_min=A_MIN,
            a_max=A_MAX,
            aspect_ratio_min=ASPECT_MIN,
            aspect_ratio_max=ASPECT_MAX,
            random_seed=0,
        )

        # convert GT and detected ellipses to comparable dict format
        gt_list = []
        for e in ellipses_gt:
            cx = e["center_x"] * scale_x
            cy = e["center_y"] * scale_y
            a = e["semi_major_axis"] * scale_x
            b = e["semi_minor_axis"] * scale_y
            if a < b:
                a, b = b, a
            angle_rad = e["orientation_angle_rad"]
            angle_deg = math.degrees(angle_rad)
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

            writer.writerow([
                image_id,
                gt["ellipse_id"],
                det["det_index"],
                gt["type"],
                f"{cx_err:.4f}",
                f"{a_err:.4f}",
                f"{b_err:.4f}",
                f"{ang_err:.4f}",
                f"{gt['cx']:.4f}",
                f"{gt['cy']:.4f}",
                f"{gt['a']:.4f}",
                f"{gt['b']:.4f}",
                f"{gt['angle_deg']:.4f}",
                f"{det['cx']:.4f}",
                f"{det['cy']:.4f}",
                f"{det['a']:.4f}",
                f"{det['b']:.4f}",
                f"{det['angle_deg']:.4f}",
            ])

    csv_file.close()
    elapsed = time.perf_counter() - start_time

    if total_pairs > 0:
        print(f"Evaluated {total_pairs} ellipse pairs.")
        print(f"Mean center error (px):  {total_center_err / total_pairs:.3f}")
        print(f"Mean semi-major error:   {total_a_err / total_pairs:.3f}")
        print(f"Mean semi-minor error:   {total_b_err / total_pairs:.3f}")
        print(f"Mean angle error (deg):  {total_angle_err / total_pairs:.3f}")
    else:
        print("No matched ellipses (check image paths and detection).")

    print(f"Total evaluation time: {elapsed:.2f} s")
    print(f"Per-ellipse errors saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
