import numpy as np
from filters import gaussian_blur, sobel_filter, max_filter

def harris_response(gray,sigma_d = 1.0, sigma_i = 1.5, k = 0.04):
    if gray.ndim != 2:
        raise ValueError("Input image must be a 2D array.")

    smoothed = gaussian_blur(gray, sigma_d)
    ix, iy = sobel_filter(smoothed)

    ixx = ix*ix
    iyy = iy*iy
    ixy = ix*iy
    sxx = gaussian_blur(ixx, sigma_i)
    syy = gaussian_blur(iyy, sigma_i)  
    sxy = gaussian_blur(ixy, sigma_i)

    det_m = (sxx * syy) - (sxy * sxy)
    trace_m = sxx + syy
    harris = det_m - k * (trace_m ** 2)
    return harris

def harris_corners(r,threshold_ratio = 0.01, nms_radius = 3, border = 8, max_points = 1000):
    if r.ndim != 2:
        raise ValueError("Input image must be a 2D array.")

    threshold = threshold_ratio * r.max()
    local_max = max_filter(r, nms_radius)
    mask = (r == local_max) & (r > threshold)
    if border > 0:
        mask[:border, :] = False
        mask[-border:, :] = False
        mask[:, :border] = False
        mask[:, -border:] = False

    ys, xs = np.nonzero(mask)
    scores = r[ys, xs]
    order = np.argsort(scores)[::-1][:max_points]
    ys,xs,scores = ys[order], xs[order], scores[order]
    corners = np.stack((ys, xs, scores), axis=-1).astype(np.float32)
    return corners

def detect_harris(gray, sigma_d = 1.0, sigma_i = 1.5, k = 0.04, threshold_ratio = 0.01, nms_radius = 3, border = 8, max_points = 1000):
    if gray.ndim != 2:
        raise ValueError("Input image must be a 2D array.")

    r = harris_response(gray, sigma_d, sigma_i, k)
    corners = harris_corners(r, threshold_ratio, nms_radius, border, max_points)
    return corners