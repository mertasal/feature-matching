import numpy as np
from filters import sobel_filter
from scale_space import build_gaussian_pyramid

def keypoint_level(sigma, s=3, sigma0=1.6):
    level = int(round(np.log2(sigma / sigma0) * s))
    o = (level - 1) // s
    i = level - s * o
    return o, i

def orientation_histogram(mag, ang, y, x, sigma, num_bins=36):
    sigma_w = 1.5 * sigma
    radius = int(round(sigma_w * 3))
    h,w = mag.shape
    y0 = max(y-radius, 0)
    y1 = min(y+radius+1, h)
    x0 = max(x-radius, 0)
    x1 = min(x+radius+1, w)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    gauss_w = np.exp(-((yy-y)**2 + (xx-x)**2) / (2 * sigma_w**2))
    bins = np.floor(ang[y0:y1, x0:x1] * num_bins / (2 * np.pi)).astype(int) % num_bins
    hist= np.bincount(bins.ravel(), weights=(mag[y0:y1, x0:x1]*gauss_w).ravel(), minlength=num_bins)
    return hist

def peak_angle(hist):
    n = len(hist)
    p = int(np.argmax(hist))
    left = hist[(p-1) % n]
    center = hist[p]
    right = hist[(p+1) % n]
    denom = left - 2 * center + right
    offset = 0.5 * (left - right) / denom if denom != 0 else 0
    angle = (p + 0.5 + offset) * 2 * np.pi / n
    return np.mod(angle, 2 * np.pi)

def assign_orientations(gray, keypoints, s=3, sigma0=1.6, num_octaves=4):
    gauss = build_gaussian_pyramid(gray, num_octaves=num_octaves, s=s, sigma0=sigma0)
    grads = {}
    result = np.zeros((len(keypoints), 4), dtype=np.float32)
    result[:, :3] = keypoints
    for n, (y, x, sigma) in enumerate(keypoints):
        o, i = keypoint_level(sigma, s=s, sigma0=sigma0)
        if (o, i) not in grads:
            ix, iy = sobel_filter(gauss[o][i])
            mag = np.hypot(ix, iy)
            ang = np.mod(np.arctan2(iy, ix), 2 * np.pi)
            grads[(o, i)] = (mag, ang)
        mag, ang = grads[(o, i)]
        f = 2 ** o
        yo = int(round(y / f))
        xo = int(round(x / f))
        so = sigma / f
        hist = orientation_histogram(mag, ang, yo, xo, so)
        result[n, 3] = peak_angle(hist)
    return result
