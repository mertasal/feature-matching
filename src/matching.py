from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np


def distance_matrix(desc1, desc2):
    sq1 = np.sum(desc1 ** 2, axis=1)
    sq2 = np.sum(desc2 ** 2, axis=1)
    dot = desc1 @ desc2.T
    d2 = sq1[:, None] + sq2[None, :] - 2 * dot
    return np.sqrt(np.maximum(d2, 0.0))


def ratio_test(D, ratio=0.75):
    D = np.asarray(D)
    if D.shape[1] < 2:
        return np.array([]), np.array([]), np.array([])

    n1 = D.shape[0]
    idx = np.argsort(D, axis=1)[:, :2]
    rows = np.arange(n1)

    d1 = D[rows, idx[:, 0]]
    d2 = D[rows, idx[:, 1]]

    keep = d1 < ratio * d2
    return rows[keep], idx[keep, 0], d1[keep]


def cross_check(D, i, j):
    D = np.asarray(D)
    i = np.asarray(i)
    j = np.asarray(j)

    best_for_j = np.argmin(D, axis=0)
    return best_for_j[j] == i

def match_descriptors(desc1, desc2, ratio=0.75, use_ratio=True, use_cross=True):
    desc1 = np.asarray(desc1)
    desc2 = np.asarray(desc2)

    if len(desc1) == 0 or len(desc2) == 0:
        return np.empty((0, 3), dtype=float)

    D = distance_matrix(desc1, desc2)

    if use_ratio:
        i, j, d = ratio_test(D, ratio=ratio)
    else:
        i = np.arange(len(desc1))
        j = np.argmin(D, axis=1)
        d = D[i, j]

    if use_cross and len(i) > 0:
        mask = cross_check(D, i, j)
        i = i[mask]
        j = j[mask]
        d = d[mask]

    return np.stack([i, j, d], axis=1)

def draw_matches(img1, img2, kp1, kp2, matches, path, correct=None, max_lines=100):
    img1 = np.asarray(img1)
    img2 = np.asarray(img2)
    kp1 = np.asarray(kp1)
    kp2 = np.asarray(kp2)
    matches = np.asarray(matches)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2), dtype=img1.dtype)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1 : w1 + w2] = img2

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(14, 6))
    plt.imshow(canvas, cmap="gray")

    if len(matches) > 0:
        order = np.argsort(matches[:, 2])[:max_lines]
        correct_arr = np.asarray(correct, dtype=bool) if correct is not None else None

        for idx in order:
            i = int(matches[idx, 0])
            j = int(matches[idx, 1])

            y1, x1 = kp1[i, 0], kp1[i, 1]
            y2, x2 = kp2[j, 0], kp2[j, 1] + w1

            if correct_arr is not None:
                color = "green" if correct_arr[idx] else "red"
            else:
                color = "yellow"

            plt.plot([x1, x2], [y1, y2], color=color, linewidth=1.0)

    plt.axis("off")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
