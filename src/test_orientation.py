import numpy as np
import matplotlib.pyplot as plt
from filters import sobel_filter
from orientation import keypoint_level, orientation_histogram, peak_angle, assign_orientations
from scale_space import detect_dog
from image_utils import load_image, to_grayscale

for n in range(1, 13):
    sigma = 1.6 * (2 ** (n / 3))
    o, i = keypoint_level(sigma)
    print(f"n: {n}, sigma: {round(sigma, 2)}, octave: {o}, level: {i}")

yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
for a, b, expected in [(1,1,45), (-1, 1, 135), (-1, -1, 225), (1, -1, 315)]:
    ramp = a * xx + b * yy
    ix, iy = sobel_filter(ramp)
    mag = np.hypot(ix, iy)
    ang = np.mod(np.arctan2(iy, ix), 2 * np.pi)
    hist = orientation_histogram(mag, ang, 32, 32, 3.0)
    found = np.degrees(peak_angle(hist))
    print("expected:", expected, "found:", round(found, 2))

gray = to_grayscale(load_image("../data/oxford/graf/img1.ppm"))
rot = np.rot90(gray)
kp1 = assign_orientations(gray, detect_dog(gray))
kp2 = assign_orientations(rot, detect_dog(rot))
W = gray.shape[1]
ty = W-1-kp1[:, 1]
tx = kp1[:, 0]
diffs = []
for n in range(len(kp1)):
    d = np.hypot(kp2[:, 0] - ty[n], kp2[:, 1] - tx[n])
    m = np.argmin(d)
    if d[m] <= 2 and np.abs(kp2[m, 2] - kp1[n, 2]) < 1e-3:
        diffs.append(np.degrees(np.mod(kp2[m, 3] - kp1[n, 3], 2 * np.pi)))
diffs = np.array(diffs)
err = np.abs((diffs - 270 + 180) % 360 - 180)
print("matching keypoints:", len(diffs), "/", len(kp1), "median error:", np.median(diffs), "in 10 degrees:", (err <= 10).mean())

plt.figure(figsize=(10, 8))
plt.imshow(gray, cmap='gray')
ax = plt.gca()
for y, x, sigma, theta in kp1:
    ax.add_patch(plt.Circle((x, y), sigma * 2, color='r', fill=False, linewidth=0.8))
    ax.plot([x, x + sigma * 2 * np.cos(theta)], [y, y + sigma * 2 * np.sin(theta)], color='y', linewidth=0.8)
plt.savefig("../results/orientation_img1.png")
plt.show()

