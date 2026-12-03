import numpy as np


def pad_image(image, r_height, r_width, mode='reflect'):
    pad_width = ((r_height, r_height), (r_width, r_width))
    return np.pad(image, pad_width, mode=mode)

def convolve(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be odd.")
    r_height, r_width = kh // 2, kw // 2
    kernel_flipped = np.flipud(np.fliplr(kernel))
    padded_image = pad_image(image, r_height, r_width)
    output = np.zeros((h,w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            output += kernel_flipped[i, j] * padded_image[i:i+h, j:j+w]
    return output

def gaussian_kernel_1d(sigma):
    if sigma <= 0:
        raise ValueError("Sigma must be positive.")
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    g = np.exp(-x**2 / (2 * sigma**2))
    g /= g.sum()
    return g.astype(np.float32)

def gaussian_blur(image, sigma):
    if image.ndim != 2:
        raise ValueError("Input image must be a 2D array.")
    if sigma <= 0:
        raise ValueError("Sigma must be positive.")
    g = gaussian_kernel_1d(sigma)
    g = g.reshape(1, -1)
    blurred = convolve(image, g)
    g = g.reshape(-1, 1)
    blurred = convolve(blurred, g)
    return blurred