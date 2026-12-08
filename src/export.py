from pathlib import Path
import numpy as np
import csv

def export_matches(path, pair_id, img1, img2, kp1, kp2, matches, scale=1.0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(matches[:, 2])
    matches = matches[order]

    i = matches[:, 0].astype(int)
    j = matches[:, 1].astype(int)

    x1 = kp1[i, 1]
    y1 = kp1[i, 0]
    x2 = kp2[j, 1]
    y2 = kp2[j, 0]

    x1 = (x1 + 0.5) * scale - 0.5
    y1 = (y1 + 0.5) * scale - 0.5
    x2 = (x2 + 0.5) * scale - 0.5
    y2 = (y2 + 0.5) * scale - 0.5

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "img1", "img2", "x1", "y1", "x2", "y2", "distance"])
        for k in range(len(matches)):
            writer.writerow([f"{pair_id}", f"{img1}", f"{img2}", f"{x1[k]:.2f}", f"{y1[k]:.2f}", f"{x2[k]:.2f}", f"{y2[k]:.2f}", f"{matches[k, 2]:.4f}"])
    return len(matches)
    