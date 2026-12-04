import numpy as np
from harris import detect_harris
from image_utils import draw_points, load_image, to_grayscale
import csv,time

def make_checkerboard(n,s):
    idx = np.arange(n*s)//s
    board = (idx[:,None] + idx[None,:]) % 2
    return board.astype(np.float32)

board = make_checkerboard(8, 20)
corners = detect_harris(board)
print("length of corners:", len(corners), "expected:", 49)

rng = np.random.default_rng(0)
noisy = board + rng.normal(0, 1e-3, board.shape).astype(np.float32)
corners_n = detect_harris(noisy)
print("Corners in noisy image:", len(corners_n), "expected:", 49)

coords = corners_n[:, :2]
nearest = np.round(coords / 20)*20
print("Nearest corners:", np.abs(nearest - coords).max())
draw_points(noisy, corners_n, "../results/harris_checkerboard.png")

img1 = load_image("../data/oxford/graf/img1.ppm")
img1_gray = to_grayscale(img1)
img3 = load_image("../data/oxford/graf/img3.ppm")
img3_gray = to_grayscale(img3)

c1 = detect_harris(img1_gray)
c3 = detect_harris(img3_gray)
print("Number of corners in img1.ppm:", len(c1))
print("Number of corners in img3.ppm:", len(c3))

draw_points(img1_gray, c1, "../results/harris_graf_img1.png")
draw_points(img3_gray, c3, "../results/harris_graf_img3.png")

def make_rotated_checkerboard(n,s,angle,size):
    ys,xs = np.mgrid[0:size, 0:size].astype(np.float32)
    center = (size-1)/2
    t = np.deg2rad(angle)
    cos_t, sin_t = np.cos(t), np.sin(t)
    u = cos_t*(xs-center) + sin_t*(ys-center)
    v = -sin_t*(xs-center) + cos_t*(ys-center)
    half_n = n*s/2
    board = (np.floor((u + half_n)/s) + np.floor((v + half_n)/s))% 2
    board= board.astype(np.float32)
    board[(np.abs(u) >= half_n) | (np.abs(v) >= half_n)] = 0.5
    g = np.arange(1,n)*s-half_n
    U,V = np.meshgrid(g,g)
    ex = center + cos_t*U - sin_t*V
    ey = center + sin_t*U + cos_t*V
    expected = np.stack((ey.ravel(), ex.ravel()), axis=1)
    return board, expected

for angle in [0, 15, 30, 45]:
    board, expected = make_rotated_checkerboard(8, 20, angle, 300)
    noisy = board + rng.normal(0, 1e-3, board.shape).astype(np.float32)
    found = detect_harris(noisy)
    diff= expected[:, None, :] - found[None, :, :2]
    dist= np.sqrt(np.sum(diff**2, axis=2))
    nearest =dist.min(axis=1)
    print(angle, "found:", len(found), "within 2px:", (nearest <= 2).sum(), "max distance:", nearest.max())
    draw_points(noisy, found, f"../results/harris_rot_{str(angle)}.png")

with open("../results/harris_params.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["k", "threshold_ratio", "n_corners", "time_ms"])
    for k in [0.04, 0.05, 0.06]:
        for tr in [0.001, 0.01, 0.05, 0.1]:
            t0 = time.perf_counter()
            pts = detect_harris(img1_gray, k=k, threshold_ratio=tr, max_points=100000)
            ms = (time.perf_counter() - t0) * 1000
            writer.writerow([k, tr, len(pts), round(ms, 1)])
            print("k:", k, "threshold_ratio:", tr, "n_corners:", len(pts), "time_ms:", round(ms, 1))
