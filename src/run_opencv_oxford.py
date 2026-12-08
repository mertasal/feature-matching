import csv, cv2, numpy as np
from evaluate import image_path, match_precision, read_homography
from image_utils import load_image, to_grayscale
from matching import match_descriptors

def opencv_sift(gray): #run_synthetic.py
    gray = np.asarray(gray, dtype=np.float64)
    img8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)

    sift = cv2.SIFT_create()
    kps, desc = sift.detectAndCompute(img8, None)

    if desc is None or len(kps) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)

    kp_rows = []
    for p in kps:
        x = p.pt[0]
        y = p.pt[1]
        sigma = p.size / 2.0
        angle = np.deg2rad(p.angle)
        kp_rows.append([y, x, sigma, angle])

    kp = np.array(kp_rows, dtype=np.float32)
    return kp, desc.astype(np.float32)

SEQUENCES = ["bark", "bikes", "boat", "graf", "leuven", "trees", "ubc", "wall"]
CHANGE = {"bark":"zoom+rotation", "bikes":"blur", "boat":"zoom+rotation", "graf":"viewpoint", "leuven":"light", "trees":"blur", "ubc":"jpeg", "wall":"viewpoint"}
total_matches = 0
total_correct = 0
with open("../results/precision_opencv.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["sequence", "change", "descriptor", "pair", "n1", "n2", "n_matches", "n_correct", "precision"])
    for seq in SEQUENCES:
        kps = []
        descs = []
        for n in range(1, 7):
            img = load_image(image_path(seq, n))
            gray = to_grayscale(img)
            kp, desc = opencv_sift(gray)
            kps.append(kp)
            descs.append(desc)
        for n in range(2, 7):
            H = read_homography(f"../data/oxford/{seq}/H1to{n}p")
            matches = match_descriptors(descs[0], descs[n-1])
            prec, n_correct, _ = match_precision(kps[0], kps[n-1], matches, H)
            writer.writerow([seq, CHANGE[seq], "opencv_sift", f"1-{n}", len(kps[0]), len(kps[n-1]), len(matches), n_correct, round(prec, 3)])
            print(f"{seq} {CHANGE[seq]} opencv_sift img1 vs img{n}: precision {prec:.3f} ({n_correct}/{len(matches)})")
            total_matches += len(matches)
            total_correct += n_correct

precision = total_correct / total_matches
print(f"Overall precision: {precision:.3f}")