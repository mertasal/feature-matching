import numpy as np
import cv2, csv
from image_utils import load_image, to_grayscale
from scale_space import detect_dog
from orientation import assign_orientations
from descriptor import compute_descriptors
from matching import match_descriptors, draw_matches
from export import export_matches

PAIRS = [(1,2), (2,3), (3,4), (4,5), (5,6)]
PREFIX = "set1"
N_IMAGES = 6
SCALE = 2000 / 1024

grays = {}
kps = {}
descs = {}

for k in range(1, N_IMAGES + 1):
    img = load_image(f"../data/own/{PREFIX}_{k}.png")
    grays[k] = to_grayscale(img)
    kps[k] = detect_dog(grays[k])
    kps[k] = assign_orientations(grays[k], kps[k])
    descs[k] = compute_descriptors(grays[k], kps[k])
with open(f"../results/{PREFIX}_matches.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["pair", "n1", "n2", "n_matches", "n_inliers", "inlier_ratio", "zoom"])
    for a, b in PAIRS:
        matches = match_descriptors(descs[a], descs[b])
        if len(matches) < 4:
            print(f"Not enough matches between {PREFIX}_{a}.png and {PREFIX}_{b}.png")
            continue
        i = matches[:, 0].astype(int)
        j = matches[:, 1].astype(int)
        pts1 = kps[a][i, :2][..., ::-1].astype(np.float32)
        pts2 = kps[b][j, :2][..., ::-1].astype(np.float32)
        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
        if H is None:
            print(f"Failed to compute homography between {PREFIX}_{a}.png and {PREFIX}_{b}.png")
            continue
        zoom = np.sqrt(abs(np.linalg.det(H[:2, :2] / H[2, 2])))
        inliers = mask.ravel().astype(bool)
        n_inl = inliers.sum()
        ratio = n_inl / len(matches)
        draw_matches(grays[a], grays[b], kps[a], kps[b], matches, f"../results/{PREFIX}_matches_{a}_{b}.png", correct = inliers)
        n_exp = export_matches(f"../results/matches/{PREFIX}_{a:02d}_{b:02d}.csv", f"{a:02d}_{b:02d}", f"{a:02d}.jpg", f"{b:02d}.jpg", kps[a], kps[b], matches, scale=SCALE)
        print(f"Matches between {PREFIX}_{a}.png and {PREFIX}_{b}.png: {n_inl}/{len(matches)} ({ratio:.2f}). keypoints: {len(kps[a])}, {len(kps[b])}. Zoom: {zoom:.3f}")
        writer.writerow([f"{a}-{b}", len(kps[a]), len(kps[b]), len(matches), n_inl, round(ratio, 3), round(zoom,3)])

