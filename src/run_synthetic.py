import csv
import matplotlib.pyplot as plt

import cv2
from pathlib import Path
import numpy as np

from descriptor import compute_descriptors, compute_patch_descriptors
from evaluate import image_path, match_precision
from image_utils import load_image, to_grayscale
from matching import match_descriptors
from orientation import assign_orientations
from scale_space import detect_dog
from transforms import rotation_matrix, scale_matrix, warp_image


def opencv_sift(gray):
    gray = np.asarray(gray, dtype=np.float64)
    img8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)

    sift = cv2.SIFT_create()
    kps, desc = sift.detectAndCompute(img8, None)

    if desc is None or len(kps) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)

    kp_rows = []
    for p in kps:
        x = p.pt[0]
        y = p.pt[1]
        sigma = p.size / 2.0
        angle = np.deg2rad(p.angle)
        kp_rows.append([y, x, sigma, angle])

    kp = np.array(kp_rows, dtype=np.float32)
    return kp, desc.astype(np.float32)

def ours(gray):
    kp = assign_orientations(gray, detect_dog(gray))
    desc = compute_descriptors(gray, kp)
    return kp, desc

def patch(gray):
    kp = assign_orientations(gray, detect_dog(gray))
    desc = compute_patch_descriptors(gray, kp)
    return kp, desc

ANGLES = [0, 15, 30, 45, 90, 180]
SCALES = [1.25, 1.5, 2, 3]
METHODS = {"ours": ours, "patch": patch, "opencv_sift": opencv_sift}

gray1 = to_grayscale(load_image(image_path("graf", 1)))
h, w = gray1.shape

base = {}
for name, fn in METHODS.items():
    base[name] = fn(gray1)

rot_prec = {name: [] for name in METHODS}
scale_prec = {name: [] for name in METHODS}

out_csv = Path("../results/synthetic.csv")
out_csv.parent.mkdir(parents=True, exist_ok=True)

with open(out_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["experiment", "value", "method", "n_matches", "n_correct", "precision"])

    for angle in ANGLES:
        H = rotation_matrix(angle, h, w)
        gray2 = warp_image(gray1, H, (h, w))

        for name, fn in METHODS.items():
            kp1, desc1 = base[name]
            kp2, desc2 = fn(gray2)
            matches = match_descriptors(desc1, desc2)
            precision, n_correct, _ = match_precision(kp1, kp2, matches, H)
            prec_rounded = round(precision, 3)

            writer.writerow(["rotation", angle, name, len(matches), n_correct, prec_rounded])
            print(
                f"angle={angle:3d} | method={name:11s} | "
                f"matches={len(matches):4d} | correct={n_correct:4d} | precision={prec_rounded:.3f}"
            )
            rot_prec[name].append(precision)

    for s in SCALES:
        H = scale_matrix(s)
        out_shape = (int(h * s), int(w * s))
        gray2 = warp_image(gray1, H, out_shape)

        for name, fn in METHODS.items():
            kp1, desc1 = base[name]
            kp2, desc2 = fn(gray2)
            matches = match_descriptors(desc1, desc2)
            precision, n_correct, _ = match_precision(kp1, kp2, matches, H)
            prec_rounded = round(precision, 3)

            writer.writerow(["scale", s, name, len(matches), n_correct, prec_rounded])
            print(
                f"exp=scale    | val={s:6} | method={name:11s} | "
                f"matches={len(matches):4d} | correct={n_correct:4d} | precision={prec_rounded:.3f}"
            )
            scale_prec[name].append(precision)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for name in METHODS:
    plt.plot(ANGLES, rot_prec[name], marker="o", label=name)

plt.title("Rotation")
plt.xlabel("angle")
plt.ylabel("precision")
plt.ylim(0, 1.05)
plt.xticks(ANGLES)
plt.legend()

plt.subplot(1, 2, 2)
for name in METHODS:
    plt.plot(SCALES, scale_prec[name], marker="o", label=name)

plt.title("Scale")
plt.xlabel("scale")
plt.ylabel("precision")
plt.ylim(0, 1.05)
plt.xticks(SCALES)

plt.tight_layout()
plt.savefig("../results/synthetic.png")