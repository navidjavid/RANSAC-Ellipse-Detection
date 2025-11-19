import argparse
import json
import math
import os
import re
import time

import cv2
import numpy as np
import matplotlib.pyplot as plt



def centers_too_close(e1, e2, center_tol=3.0):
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
# -----------------------------------------------------------
# Edge extraction (Canny)
# -----------------------------------------------------------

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


# -----------------------------------------------------------
# Ellipse distance helper
# -----------------------------------------------------------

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


# -----------------------------------------------------------
# Least-squares refinement (OpenCV fitEllipse)
# -----------------------------------------------------------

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


# -----------------------------------------------------------
# RANSAC for a single ellipse
# -----------------------------------------------------------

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


# -----------------------------------------------------------
# Multi-ellipse detection
# -----------------------------------------------------------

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
    all_ellipses = []
    remaining = points.copy()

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

        # ---- DUPLICATE SUPPRESSION USING ONLY CENTER ----
        is_dup = False
        for prev in all_ellipses:
            if centers_too_close(ellipse, prev):
                is_dup = True
                break

        if is_dup:
            # Do NOT add ellipse, but still remove its inliers
            # so RANSAC can move on to other shapes.
            remaining = remaining[~inliers]
            continue

        # Unique ellipse → keep it and remove its inliers
        all_ellipses.append(ellipse)
        remaining = remaining[~inliers]

    return all_ellipses


# -----------------------------------------------------------
# Load GT ellipses from JSON and scale to image size
# -----------------------------------------------------------

def load_gt_ellipses(json_path, image_id, img_shape, space_size=100):
    """
    json_path: path to annotations JSON
    image_id:  integer id of this image (matches 'image_id' in annotations)
    img_shape: (H, W) of the loaded image
    space_size: logical grid size used in simulation (e.g. 100)
    Returns: list of ((cx, cy), (a, b), angle_deg)
    """
    with open(json_path, "r") as f:
        root = json.load(f)

    ann_list = root["annotations"]
    H, W = img_shape[:2]

    # scale from logical space (space_size x space_size) to image size
    scale_x = W / float(space_size)
    scale_y = H / float(space_size)

    gt_ellipses = []
    for entry in ann_list:
        if entry["image_id"] == image_id:
            for e in entry.get("ellipses", []):
                cx = e["center_x"] * scale_x
                cy = e["center_y"] * scale_y
                a  = e["semi_major_axis"] * scale_x
                b  = e["semi_minor_axis"] * scale_y
                # ensure a is major semi-axis
                if a < b:
                    a, b = b, a
                ang_deg = math.degrees(e["orientation_angle_rad"])
                gt_ellipses.append(((cx, cy), (a, b), ang_deg))
            break

    return gt_ellipses


# -----------------------------------------------------------
# Plot detected + GT ellipses
# -----------------------------------------------------------

def plot_result(image, det_ellipses, gt_ellipses=None, save_path=None):
    h, w = image.shape[:2]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image, cmap="gray", origin="upper")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # y downward like image coordinates

    from matplotlib.patches import Ellipse
    colors = ["r", "b", "y", "c", "m"]

    # Detected ellipses
    for i, (center, axes, angle_deg) in enumerate(det_ellipses):
        cx, cy = center
        a, b = axes
        color = colors[i % len(colors)]
        e = Ellipse(
            (cx, cy),
            width=2 * a,
            height=2 * b,
            angle=angle_deg,
            fill=False,
            linewidth=2,
            edgecolor=color,
        )
        ax.add_patch(e)
        ax.scatter([cx], [cy], c=color, s=20)
        ax.text(cx + 2, cy - 2, f"det#{i}", color=color, fontsize=8)

    # Ground-truth ellipses (GREEN)
    if gt_ellipses:
        for j, (center, axes, ang_deg) in enumerate(gt_ellipses):
            cx, cy = center
            a, b = axes
            e = Ellipse(
                (cx, cy),
                width=2 * a,
                height=2 * b,
                angle=ang_deg,
                fill=False,
                linewidth=2,
                edgecolor="lime",
            )
            ax.add_patch(e)
            ax.scatter([cx], [cy], c="lime", s=20)
            ax.text(cx + 2, cy + 10, f"gt#{j}", color="lime", fontsize=8)

    ax.set_title(f"Detected vs GT ellipses")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
    plt.show()


# -----------------------------------------------------------
# Main
# -----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="RANSAC multi-ellipse detection + GT overlay"
    )
    parser.add_argument("--image", required=True,
                        help="Path to input image (PNG)")
    parser.add_argument("--annotations", required=True,
                        help="Path to JSON annotations file")
    parser.add_argument("--image-id", type=int, default=None,
                        help="Image ID as used in JSON (if None, try extract from filename)")
    parser.add_argument("--space-size", type=int, default=100,
                        help="Logical simulation grid size used in JSON (default 100)")
    parser.add_argument("--max-ellipses", type=int, default=3,
                        help="Max ellipses to detect")
    parser.add_argument("--iters", type=int, default=5540,
                        help="RANSAC iterations per ellipse")
    parser.add_argument("--inlier-thresh", type=float, default=3,
                        help="Inlier distance threshold in pixels")
    parser.add_argument("--min-inliers", type=int, default=20,
                        help="Minimum inliers to accept an ellipse")
    parser.add_argument("--canny-low", type=int, default=30,
                        help="Canny low threshold")
    parser.add_argument("--canny-high", type=int, default=120,
                        help="Canny high threshold")
    parser.add_argument("--save", default=None,
                        help="Optional path to save result figure (PNG)")

    args = parser.parse_args()

    A_MIN = 6.3
    A_MAX = 10.0
    ASPECT_MIN = 0.1
    ASPECT_MAX = 0.82

    # Load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {args.image}")
    H, W = img.shape[:2]

    # Determine image_id
    if args.image_id is not None:
        image_id = args.image_id
    else:
        # Try to extract a number from the filename, e.g. id_266.png -> 266
        base = os.path.basename(args.image)
        m = re.search(r"(\d+)", base)
        if not m:
            raise ValueError(
                "image-id not provided and could not extract numeric ID from filename."
            )
        image_id = int(m.group(1))

    print(f"Using image_id = {image_id}")

    # Edge extraction
    t0 = time.perf_counter()
    pts, edges = extract_edge_points_canny(
        img,
        blur_ksize=3,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
    )

    # RANSAC multi-ellipse detection
    det_ellipses = detect_multiple_ellipses_ransac(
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
    t1 = time.perf_counter()
    print(f"Detection time: {t1 - t0:.3f} s, detected {len(det_ellipses)} ellipse(s)")

    # Load GT ellipses
    gt_ellipses = load_gt_ellipses(
        args.annotations,
        image_id,
        img_shape=(H, W),
        space_size=args.space_size,
    )
    print(f"Loaded {len(gt_ellipses)} GT ellipse(s) from JSON")

    # Plot
    base_img = img  # or edges if you want to see edges instead
    plot_result(base_img, det_ellipses, gt_ellipses=gt_ellipses, save_path=args.save)


if __name__ == "__main__":
    main()
