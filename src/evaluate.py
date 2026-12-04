import numpy as np

def read_homography(path):
    H = np.loadtxt(path)
    if H.shape != (3, 3):
        raise ValueError("Homography matrix must be 3x3")
    return H

def project_points(points, H):
    xs = points[:, 1]
    ys = points[:, 0]
    ones = np.ones_like(xs)
    homog = np.stack([xs, ys, ones])
    proj = H @ homog
    px = proj[0] / proj[2]
    py = proj[1] / proj[2]
    return np.stack([py, px], axis=1)

def inside_mask(points, shape):
    h, w = shape[:2]
    y = points[:, 0]
    x = points[:, 1]
    return (y >= 0) & (y < h) & (x >= 0) & (x < w)

def repeatability(kp1, kp2, H, shape1, shape2, tol=3):
    p1 = project_points(kp1[:, :2], H)
    in1 = inside_mask(p1, shape2)
    p2_back = project_points(kp2[:, :2], np.linalg.inv(H))
    in2 = inside_mask(p2_back, shape1)
    p1 = p1[in1]
    cand = kp2[in2][ :, :2]
    if len(p1) == 0 or len(cand) == 0:
        return 0.0, 0

    diff = p1[:, None, :] - cand[None, :, :2]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    nearest = dist.min(axis=1)
    nearest_idx = dist.argmin(axis=1)
    matched = nearest <= tol
    repeated = len(np.unique(nearest_idx[matched]))
    denom = min(in1.sum(), in2.sum())
    return repeated / denom, repeated

def match_precision(kp1, kp2, matches, H, tol=3):
    if len(matches) == 0:
        return 0.0, 0, np.zeros(0, dtype=bool)
    i = matches[:, 0].astype(int)
    j = matches[:, 1].astype(int)
    p1 = project_points(kp1[i, :2], H)
    err = np.linalg.norm(p1 - kp2[j, :2], axis=1)
    correct = err <= tol
    return correct.mean(), correct.sum(), correct

def image_path(seq, n):
    ext = ".pgm" if seq == "boat" else ".ppm"
    return f"../data/oxford/{seq}/img{n}{ext}"
