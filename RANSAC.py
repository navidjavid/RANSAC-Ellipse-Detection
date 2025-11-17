import argparse
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

# optional but recommended for RAM measurement
try:
    import psutil

    def get_ram_mb():
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
except ImportError:  # fallback: no psutil
    psutil = None

    def get_ram_mb():
        return 0.0


# -----------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------

def ellipse_point_distances(points, center, axes, angle_deg):
    """
    Approximate distance of each point to an ellipse.

    points: (N, 2) array of (x, y)
    center: (cx, cy)
    axes:   (a, b)   semi-axes (not full diameters)
    angle_deg: rotation angle in degrees (OpenCV convention)
    """
    cx, cy = center
    a, b = axes
    theta = np.deg2rad(angle_deg)

    # translate
    x = points[:, 0] - cx
    y = points[:, 1] - cy

    # rotate into ellipse frame
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x_p = cos_t * x + sin_t * y
    y_p = -sin_t * x + cos_t * y

    # normalized radius
    r2 = (x_p / (a + 1e-8)) ** 2 + (y_p / (b + 1e-8)) ** 2
    r = np.sqrt(r2 + 1e-8)

    # deviation from 1 scaled by max axis -> distance in pixels
    d = np.abs(r - 1.0) * max(a, b)
    return d


# -----------------------------------------------------------
# RANSAC for a single ellipse
# -----------------------------------------------------------

def ransac_single_ellipse(points,
                          n_iters=1500,
                          inlier_thresh=1.5,
                          min_inliers=25,
                          a_min=None,
                          a_max=None,
                          aspect_ratio_min=0.8,
                          aspect_ratio_max=100.0,
                          rng=None):
    """
    Run RANSAC to detect one ellipse.

    Returns:
        best_ellipse: (center, (a, b), angle_deg) or None
        inlier_mask:  boolean mask over 'points'
    """
    if rng is None:
        rng = np.random.default_rng()

    n_pts = len(points)
    if n_pts < 5:
        return None, np.zeros(n_pts, dtype=bool)

    best_count = 0
    best_inliers = None
    best_ellipse = None

    pts = points.astype(np.float32)

    for _ in range(n_iters):
        # 1) minimal sample
        sample_idx = rng.choice(n_pts, size=5, replace=False)
        sample = pts[sample_idx].reshape(-1, 1, 2)

        # 2) LS fit from minimal set
        try:
            el = cv2.fitEllipse(sample)
        except cv2.error:
            continue

        (cx, cy), (MA, ma), angle_deg = el
        # OpenCV returns full lengths; convert to semi axes
        a = MA / 2.0
        b = ma / 2.0
        if a < b:
            a, b = b, a  # a = major semi-axis

        # 3) geometry constraints (from config.txt)
        if a_min is not None and a < a_min:
            continue
        if a_max is not None and a > a_max:
            continue

        aspect_ratio = b / (a + 1e-8)
        if not (aspect_ratio_min <= aspect_ratio <= aspect_ratio_max):
            continue

        # 4) compute inliers
        d = ellipse_point_distances(pts, (cx, cy), (a, b), angle_deg)
        inliers = d < inlier_thresh
        count = int(np.count_nonzero(inliers))

        if count > best_count and count >= min_inliers:
            best_count = count
            best_inliers = inliers
            best_ellipse = ((cx, cy), (a, b), angle_deg)

    if best_ellipse is None:
        return None, np.zeros(n_pts, dtype=bool)

    # final LS refinement on all inliers
    refined = refine_ellipse_ls(pts[best_inliers])
    if refined is not None:
        best_ellipse = refined

    return best_ellipse, best_inliers


def refine_ellipse_ls(points_inliers):
    """
    Refine ellipse parameters using cv2.fitEllipse on all inliers.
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
# Multi ellipse detection
# -----------------------------------------------------------

def detect_multiple_ellipses(points,
                             max_ellipses=3,
                             n_iters=1500,
                             inlier_thresh=1.5,
                             min_inliers=25,
                             a_min=None,
                             a_max=None,
                             aspect_ratio_min=0.0008,
                             aspect_ratio_max=10000.0,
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

        all_ellipses.append(ellipse)
        # remove inliers → next RANSAC finds different ellipse
        remaining = remaining[~inliers]

    return all_ellipses


# -----------------------------------------------------------
# Image preprocessing (Canny edges)
# -----------------------------------------------------------

def extract_edge_points_canny(gray_img,
                              blur_ksize=3,
                              canny_low=40,
                              canny_high=120):
    """
    gray_img: uint8 grayscale image.
    returns: points (N,2) array of (x, y) edge pixel coordinates.
    """
    if blur_ksize and blur_ksize > 1:
        gray_blur = cv2.GaussianBlur(gray_img, (blur_ksize, blur_ksize), 0)
    else:
        gray_blur = gray_img

    edges = cv2.Canny(gray_blur, canny_low, canny_high)
    ys, xs = np.where(edges > 0)
    pts = np.stack([xs, ys], axis=1)
    return pts, edges


# -----------------------------------------------------------
# Visualization
# -----------------------------------------------------------

def plot_result(image, ellipses, edges=None, save_path=None):
    h, w = image.shape[:2]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image, cmap='viridis', origin='upper')
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # y downwards like image coordinates

    colors = ['r', 'b', 'g', 'y', 'c', 'm']
    for i, (center, axes, angle_deg) in enumerate(ellipses):
        cx, cy = center
        a, b = axes
        color = colors[i % len(colors)]

        # matplotlib Ellipse uses width & height = full lengths
        from matplotlib.patches import Ellipse
        e = Ellipse((cx, cy),
                    width=2 * a,
                    height=2 * b,
                    angle=angle_deg,
                    fill=False,
                    linewidth=2,
                    color=color)
        ax.add_patch(e)
        ax.scatter([cx], [cy], c=color, s=25)

    ax.set_title(f"Detected {len(ellipses)} ellipse(s)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200)
    plt.show()


# -----------------------------------------------------------
# Main
# -----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Multi-ellipse detection using Canny + RANSAC + LS")
    parser.add_argument("--image", required=True,
                        help="Path to input image (e.g. one sample from dataset)")
    parser.add_argument("--max-ellipses", type=int, default=3,
                        help="Maximum number of ellipses to detect")
    parser.add_argument("--iters", type=int, default=2000,
                        help="RANSAC iterations per ellipse")
    parser.add_argument("--inlier-thresh", type=float, default=3,
                        help="Inlier distance threshold in pixels")
    parser.add_argument("--min-inliers", type=int, default=25,
                        help="Minimum inliers to accept an ellipse")
    parser.add_argument("--show-edges", action="store_true",
                        help="Debug: show Canny edges instead of original image")
    parser.add_argument("--save", default=None,
                        help="Optional path to save result figure (PNG)")
    args = parser.parse_args()

    # Parameters from your config.txt (adapt as needed)
    A_MIN = 8.0
    A_MAX = 9.0
    ASPECT_MIN = 0.3
    ASPECT_MAX = 0.85

    # ---- timing & RAM start ----
    t0 = time.perf_counter()
    ram0 = get_ram_mb()

    # 1) load image
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {args.image}")

    # 2) Canny edges
    t_edge0 = time.perf_counter()
    pts, edges = extract_edge_points_canny(img)
    t_edge1 = time.perf_counter()

    # 3) multi-ellipse detection
    t_det0 = time.perf_counter()
    ellipses = detect_multiple_ellipses(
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
    t_det1 = time.perf_counter()

    # ---- timing & RAM end ----
    t1 = time.perf_counter()
    ram1 = get_ram_mb()

    print(f"Edge extraction time  : {t_edge1 - t_edge0:.4f} s")
    print(f"Ellipse detection time: {t_det1 - t_det0:.4f} s")
    print(f"Total runtime         : {t1 - t0:.4f} s")
    if psutil is not None:
        print(f"RAM now: {ram1:.1f} MB  (delta {ram1 - ram0:+.1f} MB)")
    else:
        print("psutil not installed → RAM usage not measured.")

    print(f"Detected {len(ellipses)} ellipse(s).")

    # 4) visualization
    base_img = edges if args.show_edges else img
    plot_result(base_img, ellipses, edges=edges, save_path=args.save)


if __name__ == "__main__":
    main()
