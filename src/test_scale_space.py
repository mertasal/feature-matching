import numpy as np
import matplotlib.pyplot as plt
from scale_space import build_gaussian_pyramid, build_dog_pyramid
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
