import numpy as np
import matplotlib.pyplot as plt
from scale_space import build_gaussian_pyramid, build_dog_pyramid, detect_dog
from image_utils import load_image, to_grayscale

gray = to_grayscale(load_image("../data/oxford/graf/img1.ppm"))
gauss = build_gaussian_pyramid(gray)
dog = build_dog_pyramid(gauss)

for o in range(len(gauss)):
    print("octave", o , "gauss", len(gauss[o]), "gauss[0].shape", gauss[o][0].shape, "dog", len(dog[o]))

print("dog min", np.min(dog[0][1]), "dog max", np.max(dog[0][1]))

plt.figure(figsize=(15, 5))

for i in range(6):
    plt.subplot(2, 6, i + 1)
    plt.imshow(gauss[0][i], cmap='gray')
    plt.title(f'Gaussian {1.6 * (2 ** (i / 3)):.2f}')

for i in range(5):
    plt.subplot(2, 6, 6 + i + 1)
    plt.imshow(dog[0][i], cmap='gray', vmin=-0.05, vmax=0.05)

plt.savefig("../results/scale_space_oct0.png")
plt.show()

for R in [5, 10, 20]:
    yy, xx = np.mgrid[0:256, 0:256]
    disk = np.where(((yy - 128) ** 2 + (xx - 128) ** 2) <= R ** 2, 1.0, 0.0)
    disk = disk.astype(np.float32)
    kp = detect_dog(disk)
    print("R:", R, "expected sigma:", R/np.sqrt(2), "found keypoints:", kp)

kp = detect_dog(gray)
print("number of keypoints found:", len(kp))
print("sigmas:", np.unique(kp[:, 2]))

kp_noedge = detect_dog(gray, edge_ratio=1e9)
print("number of keypoints found with no edge filtering:", len(kp_noedge), "with edge filtering:", len(kp))

plt.figure(figsize=(10, 8))
plt.imshow(gray, cmap='gray')
ax = plt.gca()
for y, x, sigma in kp:
    ax.add_patch(plt.Circle((x, y), sigma * 3, color='r', fill=False, linewidth=0.8))
plt.savefig("../results/dog_keypoints_img1.png")
plt.show()