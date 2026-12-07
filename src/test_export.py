import numpy as np
import csv
from export import export_matches

kp1 = np.array([[10, 20, 2, 0], [30, 40, 2, 0]], dtype=np.float32)
kp2 = np.array([[15, 25, 2, 0], [35, 45, 2, 0]], dtype=np.float32)
matches = np.array([[1, 0, 0.5], [0, 1, 0.2]], dtype=np.float32)
n = export_matches("../results/test_export.csv", "test", "a.png", "b.png", kp1, kp2, matches)

with open("../results/test_export.csv", "r", newline="") as f:
    reader = csv.reader(f)
    rows = list(reader)
    print(f"number of rows expected(3): {len(rows)}")
    print(f"distance expected(0.2000): {rows[1][7]}")
    print(f"x1 expected(20.00): {rows[1][3]}")
    print(f"y1 expected(10.00): {rows[1][4]}")
print(f"n expected(2): {n}")

n_empty = export_matches("../results/test_export_empty.csv", "test", "a.png", "b.png", kp1, kp2, np.empty((0, 3), dtype=np.float32))
with open("../results/test_export_empty.csv", "r", newline="") as f:
    reader = csv.reader(f)
    rows_empty = list(reader)
print(f"number of rows expected(1): {len(rows_empty)}")
print(f"empty expected(0): {n_empty}")               