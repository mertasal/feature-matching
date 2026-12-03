import numpy as np
import cv2
import matplotlib.pyplot as plt
from filters import convolve, gaussian_blur, gaussian_kernel_1d, pad_image
from image_utils import load_image, to_grayscale

img = load_image("../data/oxford/graf/img1.ppm")
img = to_grayscale(img)
k1= np.zeros((3,3))
k1[1,1] = 1
out1 = convolve(img, k1)
print("Output(3x3) with kernel k1:\n", np.allclose(out1, img))
k2 = np.array([[0, 0, 1, 0, 0]], dtype=np.float32)
out2 = convolve(img, k2)
print("Output(1x5) with kernel k2:\n", np.allclose(out2, img))
k3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
ref3 = cv2.filter2D(img, -1, np.flip(k3), borderType=cv2.BORDER_REFLECT_101)
out3 = convolve(img, k3)
print("Output(3x3) with kernel k3:\n", np.allclose(out3, ref3, atol=1e-5))
k4 = np.ones((5, 5), dtype=np.float32) / 25
out4 = convolve(img, k4)

g = gaussian_kernel_1d(1.5)
print("Gaussian kernel sum: ", g.sum())
print("Test symmetric:", np.allclose(g, g[::-1]))
mine = gaussian_blur(img, 2)
ref = cv2.GaussianBlur(img, (0, 0), 2, borderType=cv2.BORDER_REFLECT_101)
print("Max filter difference:", np.abs(mine - ref).max())

plt.subplot(1, 4, 1)
plt.imshow(img, cmap='gray')
plt.subplot(1, 4, 2)
plt.imshow(gaussian_blur(img, 1), cmap='gray')
plt.subplot(1, 4, 3)
plt.imshow(gaussian_blur(img, 2), cmap='gray')
plt.subplot(1, 4, 4)
plt.imshow(gaussian_blur(img, 3), cmap='gray')
plt.show()