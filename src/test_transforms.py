import numpy as np 
from descriptor import compute_descriptors
from evaluate import image_path, match_precision
from image_utils import load_image, to_grayscale
from matching import draw_matches, match_descriptors
from orientation import assign_orientations
from scale_space import detect_dog
from transforms import rotation_matrix, scale_matrix, warp_image

R = rotation_matrix(37, 101, 201)
print("37:", R @ np.array([100, 50, 1]), "expected: [100 50 1]")

R = rotation_matrix(90, 101, 201)
print("90:", R @ np.array([110, 50, 1]), "expected: [100 60 1]")


S = scale_matrix(2)
print("2X:", S @ np.array([10, 5, 1]), "expected: [20, 10, 1]")

S = scale_matrix(1.5)
print("3X:", S @ np.array([0, 0, 1]), "expected: [0, 0, 1]")


img1 = np.array([[0, 1]], dtype=float)
out1 = warp_image(img1, scale_matrix(2), (1, 4))
expected1 = np.array([[0.0, 0.5, 1.0, 0.0]])
print("scale 2:", out1, "max diff:", np.max(np.abs(out1 - expected1)))


img2 = np.arange(6, dtype=float).reshape(2, 3)
out2 = warp_image(img2, np.eye(3), (2, 3))
print("identity allclose:", np.allclose(out2, img2))


img3 = np.arange(25, dtype=float).reshape(5, 5)
out3 = warp_image(img3, rotation_matrix(90, 5, 5), (5, 5))
max_err3 = np.abs(out3 - np.rot90(img3, k=-1)).max()
print("90 deg rot max diff:", max_err3)



gray1 = to_grayscale(load_image(image_path("graf", 1)))

h, w = gray1.shape

H = rotation_matrix(30, h, w)
gray2 = warp_image(gray1, H, (h, w))

kp1 = assign_orientations(gray1, detect_dog(gray1))
kp2 = assign_orientations(gray2, detect_dog(gray2))

desc1 = compute_descriptors(gray1, kp1)
desc2 = compute_descriptors(gray2, kp2)

matches = match_descriptors(desc1, desc2)

precision, num_correct, correct = match_precision(kp1, kp2, matches, H)

print(f"Matches found: {len(matches)} (correct: {num_correct})")
print(f"Precision: {precision:.4f}")

draw_matches(gray1, gray2, kp1, kp2, matches, "../results/rot30_matches.png", correct=correct)