import argparse
import json
import math


def main():
    parser = argparse.ArgumentParser(
        description="Compute min distance between centers of secondary ellipses across dataset"
    )
    parser.add_argument(
        "--annotations",
        required=True,
        help="Path to the JSON annotations file",
    )
    args = parser.parse_args()

    # Load JSON
    with open(args.annotations, "r") as f:
        root = json.load(f)

    ann_list = root["annotations"]

    all_distances = []
    images_with_pairs = 0
    total_pairs = 0

    # Track global minimum: [min_distance, image_id, ellipse_id_1, ellipse_id_2]
    global_min = [float("inf"), None, None, None]

    for entry in ann_list:
        image_id = entry["image_id"]
        ellipses = entry.get("ellipses", [])

        # collect secondary ellipses for this image
        secondaries = [
            e for e in ellipses
            if e.get("type", "").lower() == "secondary"
        ]

        n_sec = len(secondaries)
        if n_sec < 2:
            continue  # need at least 2 secondary ellipses

        images_with_pairs += 1

        # compute pairwise distances between secondary ellipses
        for i in range(n_sec):
            cx_i = secondaries[i]["center_x"]
            cy_i = secondaries[i]["center_y"]
            id_i = secondaries[i].get("ellipse_id", i)

            for j in range(i + 1, n_sec):
                cx_j = secondaries[j]["center_x"]
                cy_j = secondaries[j]["center_y"]
                id_j = secondaries[j].get("ellipse_id", j)

                d = math.hypot(cx_i - cx_j, cy_i - cy_j)
                all_distances.append(d)
                total_pairs += 1

                # update global minimum
                if d < global_min[0]:
                    global_min[:] = [d, image_id, id_i, id_j]

    if not all_distances:
        print("No images with at least two secondary ellipses found.")
        return

    min_dist = min(all_distances)
    max_dist = max(all_distances)
    avg_dist = sum(all_distances) / len(all_distances)

    print(f"Images with >=2 secondary ellipses: {images_with_pairs}")
    print(f"Total secondary-secondary pairs   : {total_pairs}")
    print(f"Min center distance               : {min_dist:.4f}")
    print(f"Mean center distance              : {avg_dist:.4f}")
    print(f"Max center distance               : {max_dist:.4f}")

    # report global minimum with image and ellipse IDs
    d_min, img_id, e1, e2 = global_min
    print("\nImage with minimum secondary-secondary center distance:")
    print(f"  Image ID     : {img_id}")
    print(f"  Ellipse IDs  : {e1} and {e2}")
    print(f"  Min distance : {d_min:.4f} pixels")


if __name__ == "__main__":
    main()
