from filters import sobel_filter
import numpy as np
from scale_space import build_gaussian_pyramid
from orientation import keypoint_level

def make_grid():
    coords = np.arange(16) - 7.5
    dy, dx = np.meshgrid(coords, coords, indexing="ij")
    return dy, dx

def sample_positions(y, x, sigma, angle):
    dy, dx = make_grid()

    step = 3 * sigma / 4
    dy = dy * step
    dx = dx * step

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    rx = cos_a * dx - sin_a * dy
    ry = sin_a * dx + cos_a * dy

    ys = y + ry
    xs = x + rx
    return ys, xs

def bilinear_sample(img, ys, xs):
    h, w = img.shape[:2]

    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = y0 + 1
    x1 = x0 + 1

    fy = ys - y0
    fx = xs - x0

    y0_c = np.clip(y0, 0, h - 1)
    y1_c = np.clip(y1, 0, h - 1)
    x0_c = np.clip(x0, 0, w - 1)
    x1_c = np.clip(x1, 0, w - 1)

    top_left = img[y0_c, x0_c]
    top_right = img[y0_c, x1_c]
    bottom_left = img[y1_c, x0_c]
    bottom_right = img[y1_c, x1_c]

    return (
        (1 - fy) * (1 - fx) * top_left
        + (1 - fy) * fx * top_right
        + fy * (1 - fx) * bottom_left
        + fy * fx * bottom_right
    )

def sample_gradients(ix, iy, y, x, sigma, angle):
    ys, xs = sample_positions(y, x, sigma, angle)

    gx = bilinear_sample(ix, ys, xs)
    gy = bilinear_sample(iy, ys, xs)

    mag = np.hypot(gx, gy)
    abs_angle = np.arctan2(gy, gx)

    rel_angle = (abs_angle - angle) % (2 * np.pi)

    dy, dx = make_grid()
    w = np.exp(-(dy**2 + dx**2) / (2 * 8**2))
    weighted_mag = mag * w

    return weighted_mag, rel_angle

def build_histogram(weighted_mag, rel_angle):
    bin_width = (2 * np.pi) / 8
    bins = (np.floor(rel_angle / bin_width).astype(int)) % 8

    cells = np.arange(16) // 4
    cell_r, cell_c = np.meshgrid(cells, cells, indexing="ij")

    index = cell_r * 32 + cell_c * 8 + bins
    hist = np.bincount(index.ravel(), weights=weighted_mag.ravel(), minlength=128)
    return hist

def normalize_descriptor(hist):
    norm = np.linalg.norm(hist)
    if norm < 1e-12:
        return np.zeros(128)

    v = hist / norm
    v = np.minimum(v, 0.2)

    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return np.zeros(128)

    return v / norm

def compute_descriptors(gray, keypoints, s=3, sigma0=1.6, num_octaves=4):
    pyramid = build_gaussian_pyramid(
        gray, num_octaves=num_octaves, s=s, sigma0=sigma0
    )
    grads = {}
    result = np.zeros((len(keypoints), 128), dtype=np.float32)

    for n, (y, x, sigma, angle) in enumerate(keypoints):
        o, i = keypoint_level(sigma, s=s, sigma0=sigma0)

        if (o, i) not in grads:
            ix, iy = sobel_filter(pyramid[o][i])
            grads[(o, i)] = (ix, iy)

        ix, iy = grads[(o, i)]

        f = 2 ** o
        yo = y / f
        xo = x / f
        so = sigma / f

        weighted_mag, rel_angle = sample_gradients(ix, iy, yo, xo, so, angle)
        hist = build_histogram(weighted_mag, rel_angle)
        desc = normalize_descriptor(hist)
        result[n] = desc

    return result

def compute_patch_descriptors(gray, keypoints, r=4):
    keypoints = np.asarray(keypoints)
    size = 2 * r + 1
    result = np.zeros((len(keypoints), size * size), dtype=np.float32)

    for n in range(len(keypoints)):
        y = int(round(keypoints[n, 0]))
        x = int(round(keypoints[n, 1]))

        if y - r < 0 or x - r < 0:
            continue
        patch = gray[y - r : y + r + 1, x - r : x + r + 1]
        if patch.shape != (size, size):
            continue

        v = patch.astype(np.float64).flatten()

        v = v - v.mean()
        s = v.std()
        if s > 1e-12:
            v = v / s

        result[n] = v

    return result