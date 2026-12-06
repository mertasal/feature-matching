from pathlib import Path
import numpy as np
from descriptor import bilinear_sample

def rotation_matrix(angle_deg,h ,w):
    cx = (w-1)/2
    cy = (h-1)/2
    
    radian = np.deg2rad(angle_deg)
    cos = np.cos(radian)
    sin = np.sin(radian)

    R = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]], dtype=float)
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=float)
    T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=float)

    return T2 @ R @ T1

def scale_matrix(s):
    S = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=float)
    return S

def warp_image(img, H, out_shape):
    h_out, w_out = out_shape
    ys, xs = np.meshgrid(np.arange(h_out), np.arange(w_out), indexing="ij")

    pts_h = np.stack([xs.ravel(), ys.ravel(), np.ones(h_out * w_out)])

    Hinv = np.linalg.inv(H)
    sonuc = Hinv @ pts_h

    src_x = sonuc[0] / sonuc[2]
    src_y = sonuc[1] / sonuc[2]

    values = bilinear_sample(img, src_y, src_x)

    h, w = img.shape[:2]
    inside = (src_y >= -1e-6) & (src_y <= h - 1 + 1e-6) & (src_x >= -1e-6) & (src_x <= w - 1 + 1e-6)
    values[~inside] = 0

    return values.reshape(h_out, w_out)

def save_homography(H, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, H)