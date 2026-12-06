import numpy as np
from descriptor import compute_descriptors
from evaluate import image_path, match_precision, read_homography
from image_utils import load_image, to_grayscale
from matching import distance_matrix, draw_matches, match_descriptors, ratio_test, cross_check
from orientation import assign_orientations
from scale_space import detect_dog

a = np.array([[0, 0], [3, 4]], dtype=float)
b = np.array([[0, 0], [0, 4]], dtype=float)

d = distance_matrix(a, b)
expected = np.array([[0.0, 4.0], [5.0, 3.0]])
print("Small example matrix:\n", d)
print("Expected matrix:\n", expected)

rng = np.random.default_rng(42)
r1 = rng.random((5, 128))
r2 = rng.random((7, 128))

d_rand = distance_matrix(r1, r2)
single_pair = np.linalg.norm(r1[2] - r2[3])
print("Random [2, 3]:", d_rand[2, 3], " expected:", single_pair)



D = np.array([
    [1, 5, 6],
    [4, 5, 9],
    [7, 2, 3],
], dtype=float)

i_idx, j_idx, dists = ratio_test(D, ratio=0.75)
print("ratio=0.75 -> Matched rows (i):", i_idx, " expected: [0 2]")
print("ratio=0.75 -> Matched cols (j):", j_idx, " expected: [0 1]")
print("ratio=0.75 -> Matched distances:", dists, " expected: [1. 2.]")

i_idx_85, j_idx_85, dists_85 = ratio_test(D, ratio=0.85)
print("ratio=0.85 -> Matched rows (i):", i_idx_85, " expected: [0 1 2]")
print("ratio=0.85 -> Matched cols (j):", j_idx_85, " expected: [0 0 1]")
print("ratio=0.85 -> Matched distances:", dists_85, " expected: [1. 4. 2.]")

D_short = np.array([[1.0], [2.0], [3.0]])
empty_i, empty_j, empty_d = ratio_test(D_short)
print("Short D counts:", len(empty_i), len(empty_j), len(empty_d), "expected: 0 0 0")


D = np.array([
    [1, 5, 6],
    [2, 8, 9],
    [7, 2, 3],
], dtype=float)

i = np.array([0, 1, 2])
j = np.array([0, 0, 1])

result = cross_check(D, i, j)
print("Cross check result:", result, " expected: [ True False  True]")


rng = np.random.default_rng(0)
desc1 = rng.random((10, 128))
perm = rng.permutation(10)
desc2 = desc1[perm]

m = match_descriptors(desc1, desc2)
i = m[:, 0].astype(int)
j = m[:, 1].astype(int)

print("All perm[j] == i (expected True):", np.all(perm[j] == i))
print("Match count:", len(m), "| expected: 10")
print("Distances:", m[:, 2], "| expected: all 0.0")



img1 = to_grayscale(load_image(image_path("graf", 1)))
img2 = to_grayscale(load_image(image_path("graf", 2)))

kp1 = assign_orientations(img1, detect_dog(img1))
kp2 = assign_orientations(img2, detect_dog(img2))

desc1 = compute_descriptors(img1, kp1)
desc2 = compute_descriptors(img2, kp2)

matches = match_descriptors(desc1, desc2)

H = read_homography("../data/oxford/graf/H1to2p")
precision, num_correct, correct = match_precision(kp1, kp2, matches, H)

print(f"Matches found: {len(matches)} (correct: {num_correct})")
print(f"Precision: {precision:.4f} | Ref -> OpenCV SIFT: ~0.92, Random: ~0.001")

draw_matches(img1, img2, kp1, kp2, matches, "../results/graf_1_2_matches.png", correct=correct)