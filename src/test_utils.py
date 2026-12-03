import matplotlib.pyplot as plt
import numpy as np
from image_utils import load_image, to_grayscale, resize_image,draw_points

img = load_image("../data/oxford/graf/img1.ppm")
gray_img = to_grayscale(img)
small,scale = resize_image(gray_img, 400)
print("original shape:", gray_img.shape)
print("resized shape:", small.shape)
print("scale:", scale)
print("min:", np.min(small))
print("max:", np.max(small))

plt.subplot(1, 2, 1)
plt.imshow(gray_img, cmap='gray')
plt.subplot(1, 2, 2)
plt.imshow(small, cmap='gray')
plt.show()

pts = np.array([[50, 100], [200, 300], [100, 350]])
draw_points(small, pts, "../results/test_points.png")