import numpy as np
from harris import detect_harris
from image_utils import draw_points, load_image, to_grayscale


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
