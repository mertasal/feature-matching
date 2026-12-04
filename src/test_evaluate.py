import numpy as np
import cv2
from evaluate import read_homography, project_points, inside_mask, repeatability, match_precision
from scale_space import detect_dog
from image_utils import load_image, to_grayscale

def image_path(seq, n):
    ext = ".pgm" if seq == "boat" else ".ppm"
    return f"../data/oxford/{seq}/img{n}{ext}"

pts = np.array([[10, 20], [100, 50]], dtype=np.float32)
print(project_points(pts, np.eye(3)))
T = np.array([[1, 0, 10], [0, 1, -5], [0, 0, 1]], dtype=float)
print(project_points(pts, T))

H = read_homography("../data/oxford/graf/H1to2p")
back = project_points(project_points(pts, H), np.linalg.inv(H))
print(np.allclose(back, pts, atol = 1e-3))

test_pts = np.array([[0, 0], [-1, 5], [639, 799], [640, 0]], dtype=float)
print(inside_mask(test_pts, (640,800)))

for seq in ["graf", "bikes"]:
    g1 = to_grayscale(load_image(image_path(seq, 1)))
    k1 = detect_dog(g1)
    for n in range(2, 7):
        gn = to_grayscale(load_image(image_path(seq, n)))
        kn = detect_dog(gn)
        H = read_homography(f"../data/oxford/{seq}/H1to{n}p")
        rep, count = repeatability(k1, kn, H, g1.shape, gn.shape)
        print(f"{seq} img1 vs img{n}: repeatability {rep:.3f} ({count})")

g1 = to_grayscale(load_image(image_path("graf", 1)))
g2 = to_grayscale(load_image(image_path("graf", 2)))
u1 = (g1 * 255).astype(np.uint8)
u2 = (g2 * 255).astype(np.uint8)
sift = cv2.SIFT_create()
kpa, da = sift.detectAndCompute(u1, None)
kpb, db = sift.detectAndCompute(u2, None)
K1 = np.array([[k.pt[1], k.pt[0]]for k in kpa])
K2 = np.array([[k.pt[1], k.pt[0]]for k in kpb])
knn = cv2.BFMatcher().knnMatch(da, db, k=2)
matches = []
for m, n in knn:
    if m.distance < 0.75 * n.distance:
        matches.append([m.queryIdx, m.trainIdx, m.distance])
matches = np.array(matches)
H = read_homography("../data/oxford/graf/H1to2p")
prec, n_correct, correct = match_precision(K1, K2, matches, H)
print(f"SIFT matches: {len(matches)}, correct: {n_correct}, precision: {prec:.3f}")

rng = np.random.default_rng(0)
M = 1000
rand = np.stack([rng.integers(0, len(K1), size=M), rng.integers(0, len(K2), size=M), np.zeros(M)],axis=1)
rand_prec, rand_correct,_ = match_precision(K1, K2, rand, H)
print(f"Random matches: {len(rand)}, correct: {rand_correct}, precision: {rand_prec:.3f}")
