import numpy as np
from filters import gaussian_blur, max_filter

def build_gaussian_pyramid(gray, num_octaves=4, s=3, sigma0=1.6):
    if gray.ndim != 2:
        raise ValueError("Input image must be grayscale")
    k = 2 ** (1 / s)
    pyramid = []
    base = gaussian_blur(gray, sigma=np.sqrt(sigma0**2 - (0.5)**2))
    for o in range(num_octaves):
        octave= [base]
        for i in range(1, s + 3):
            sigma_prev = sigma0 * (k ** (i - 1))
            sigma_curr = sigma0 * (k ** i)
            sigma_diff = np.sqrt(sigma_curr**2 - sigma_prev**2)
            blurred = gaussian_blur(octave[-1], sigma=sigma_diff)
            octave.append(blurred)
        pyramid.append(octave)
        base = octave[s][::2, ::2]  # Downsample by a factor of 2
    return pyramid

def build_dog_pyramid(gaussian_pyramid):
    dog_pyramid = []
    for octave in gaussian_pyramid:
        dog_octave = []
        for i in range(len(octave)-1):
            dog = octave[i+1] - octave[i]
            dog_octave.append(dog)
        dog_pyramid.append(dog_octave)
    return dog_pyramid

def find_extrema(dog_pyr, s = 3, sigma0 = 1.6, contrast_threshold = 0.03, edge_ratio = 10, border = 5, max_points = None):
    k = 2 ** (1 / s)
    keypoints = []
    strengths = []
    for o, dog_octave in enumerate(dog_pyr):
        for i in range(1, s + 1):
            prev,curr,nxt = dog_octave[i-1], dog_octave[i], dog_octave[i+1]
            local_max = np.maximum(np.maximum(max_filter(prev, 1), max_filter(curr, 1)), max_filter(nxt, 1))
            local_min = - np.maximum(np.maximum(max_filter(-prev, 1), max_filter(-curr, 1)), max_filter(-nxt, 1))
            mask = (((curr == local_max) | (curr == local_min)) & (np.abs(curr) >= contrast_threshold))
            if border > 0:
                mask[:border, :] = False
                mask[-border:, :] = False
                mask[:, :border] = False
                mask[:, -border:] = False
            ys, xs = np.nonzero(mask)
            dxx = curr[ys, xs + 1] + curr[ys, xs - 1] - 2 * curr[ys, xs]
            dyy = curr[ys + 1, xs] + curr[ys - 1, xs] - 2 * curr[ys, xs]
            dxy = (curr[ys + 1, xs + 1] - curr[ys + 1, xs - 1] - curr[ys - 1, xs + 1] + curr[ys - 1, xs - 1]) / 4
            trace = dxx + dyy
            det = dxx * dyy - dxy ** 2
            keep = (det > 0) & ((trace ** 2 * edge_ratio) < ((edge_ratio + 1) ** 2 *det))
            xs = xs[keep]
            ys = ys[keep]
            scale = 2**o
            sigma = sigma0 * (k ** i) * scale
            points = np.stack((ys * scale, xs * scale, np.full(len(ys), sigma)), axis=1)
            keypoints.append(points)
            strengths.append(np.abs(curr[ys, xs]))
    result = np.concatenate(keypoints).astype(np.float32)
    strength = np.concatenate(strengths).astype(np.float32)
    if max_points is not None: 
        order = np.argsort(strength)[::-1][:max_points]
        result = result[order]
    return result

def detect_dog(gray, num_octaves=4, s=3, sigma0=1.6, contrast_threshold=0.03, edge_ratio=10, border=5, max_points=None):
    gauss = build_gaussian_pyramid(gray, num_octaves, s, sigma0)
    dog = build_dog_pyramid(gauss)
    return find_extrema(dog, s, sigma0, contrast_threshold, edge_ratio, border, max_points)
