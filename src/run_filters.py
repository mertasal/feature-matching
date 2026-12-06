import csv
from pathlib import Path
from image_utils import load_image, to_grayscale
from scale_space import detect_dog
from orientation import assign_orientations
from descriptor import compute_descriptors
from matching import match_descriptors
from evaluate import image_path, read_homography, match_precision


gray1 = to_grayscale(load_image(image_path("graf", 1)))
gray2 = to_grayscale(load_image(image_path("graf", 2)))

kp1 = assign_orientations(gray1, detect_dog(gray1))
kp2 = assign_orientations(gray2, detect_dog(gray2))

desc1 = compute_descriptors(gray1, kp1)
desc2 = compute_descriptors(gray2, kp2)

H = read_homography("../data/oxford/graf/H1to2p")

SETTINGS = [
    ("No Filter",    False, False),
    ("Only Ratio",   True,  False),
    ("Only Cross",   False,  True),
    ("Ratio and Cross",   True,  True)
]

out_csv = Path("../results/filters.csv")
out_csv.parent.mkdir(parents=True, exist_ok=True)

with open(out_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["setting", "n_matches", "n_correct", "precision"])

    for name, r, c in SETTINGS:
        matches = match_descriptors(desc1, desc2, use_ratio=r, use_cross=c)
        precision, n_correct, _ = match_precision(kp1, kp2, matches, H)
        prec_rounded = round(precision, 3)

        writer.writerow([name, len(matches), n_correct, prec_rounded])
        print(
            f"{name:16s}  matches={len(matches):4d} "
            f"correct={n_correct:4d}  precision={prec_rounded:.3f}"
        )