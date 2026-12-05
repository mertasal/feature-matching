import numpy as np
from descriptor import (
    make_grid, sample_positions, bilinear_sample, sample_gradients,
    build_histogram, normalize_descriptor, compute_descriptors, compute_patch_descriptors,
)
from filters import sobel_filter
from image_utils import load_image, to_grayscale

dy, dx = make_grid()
print("grid:", dy.shape, dy[0, 0], dy[15, 0], dx[0, 15])

ys, xs = sample_positions(0, 0, 4 / 3, 0)
print("identity:", ys[0, 0], xs[0, 0], "expected: -7.5, -7.5")
ys, xs = sample_positions(0, 0, 4 / 3, np.pi / 2)
print("rotate 90:", ys[0, 0], xs[0, 0], "expected: -7.5, 7.5")
ys, xs = sample_positions(100, 200, 4 / 3, 0)
print("shift:", ys[0, 0], xs[0, 0], "expected: 92.5, 192.5")

img = np.arange(16, dtype=float).reshape(4, 4)
print("integer:", bilinear_sample(img, np.array([1.0]), np.array([2.0]))[0], "expected: 6.0")
print("fractional:", bilinear_sample(img, np.array([1.5]), np.array([2.5]))[0], "expected: 8.5")
print("out of bounds:", bilinear_sample(img, np.array([10.0]), np.array([10.0]))[0], "expected: 15.0")

img = np.tile(np.arange(64, dtype=float), (64, 1))
ix, iy = sobel_filter(img)
w_mag, rel_angle = sample_gradients(ix, iy, 32, 32, 1.6, 0)
print("angle=0 -> rel_angle all 0:", np.allclose(rel_angle, 0))
_, rel_angle_90 = sample_gradients(ix, iy, 32, 32, 1.6, np.pi / 2)
print("angle=pi/2 -> rel_angle all 3pi/2:", np.allclose(rel_angle_90, 3 * np.pi / 2))
print("center > corner:", w_mag[7, 7] > w_mag[0, 0])


h = build_histogram(np.ones((16, 16)), np.zeros((16, 16)))
print("hist length 128:", len(h))
print("each cell bin 0 = 16:", np.allclose(h[0::8], 16), "| total 256:", h.sum())

d = normalize_descriptor(np.random.rand(128))
print("norm 1:", np.isclose(np.linalg.norm(d), 1))
print("zero vector -> no NaN:", not np.isnan(normalize_descriptor(np.zeros(128))).any())

img = np.arange(400, dtype=np.float32).reshape(20, 20)
pd = compute_patch_descriptors(img, np.array([[10, 10], [0, 0]]), r=2)
print("patch shape (2, 25):", pd.shape)
print("patch mean 0, std 1:", np.isclose(pd[0].mean(), 0, atol=1e-6), np.isclose(pd[0].std(), 1, atol=1e-6))
print("border -> zero row:", np.all(pd[1] == 0))

img = to_grayscale(load_image("../data/oxford/graf/img1.ppm")).astype(np.float32)
keypoints = [(100, 150, 1.6, 0.0), (120, 200, 3.2, 1.0)]
desc = compute_descriptors(img, keypoints)
print("descriptor shape (2, 128):", desc.shape)
print("row norms 1:", np.allclose(np.linalg.norm(desc, axis=1), 1))
print("brightness invariant:", np.allclose(desc, compute_descriptors(2 * img + 30, keypoints), atol=1e-4))