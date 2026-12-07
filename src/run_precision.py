import numpy as np
import csv, time, matplotlib.pyplot as plt
from scale_space import detect_dog
from orientation import assign_orientations
from descriptor import compute_descriptors, compute_patch_descriptors
from matching import match_descriptors
from evaluate import read_homography, image_path, match_precision
from image_utils import load_image, to_grayscale

SEQUENCES = ["bark", "bikes", "boat", "graf", "leuven", "trees", "ubc", "wall"]
CHANGE = {"bark":"zoom+rotation", "bikes":"blur", "boat":"zoom+rotation", "graf":"viewpoint", "leuven":"light", "trees":"blur", "ubc":"jpeg", "wall":"viewpoint"}
DESCRIPTORS = {"patch": compute_patch_descriptors, "sift": compute_descriptors}

def run_precision(out_name):
    precs = {}
    with open(f"../results/{out_name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "change", "descriptor", "pair", "n1", "n2", "n_matches", "n_correct", "precision", "time_ms"])
        for seq in SEQUENCES:
            grays = []
            for n in range(1, 7):
                img = load_image(image_path(seq, n))
                gray = to_grayscale(img)
                grays.append(gray)
            kps = []
            for gray in grays:
                kp = detect_dog(gray)
                kp = assign_orientations(gray, kp)
                kps.append(kp)
            for name, describe in DESCRIPTORS.items():
                t0 = time.perf_counter()
                descs = []
                for gray, kp in zip(grays, kps):
                    desc = describe(gray, kp)
                    descs.append(desc)
                ms = (time.perf_counter() - t0) / 6 * 1000
                precs[(seq, name)] = []
                for n in range(2, 7):
                    H = read_homography(f"../data/oxford/{seq}/H1to{n}p")
                    matches = match_descriptors(descs[0], descs[n-1])
                    prec, n_correct, _ = match_precision(kps[0], kps[n-1], matches, H)
                    writer.writerow([seq, CHANGE[seq], name, f"1-{n}", len(kps[0]), len(kps[n-1]), len(matches), n_correct, round(prec, 3), round(ms, 1)])
                    print(f"{seq} {CHANGE[seq]} {name} img1 vs img{n}: precision {prec:.3f} ({n_correct}/{len(matches)}) time {ms:.1f} ms")
                    precs[(seq, name)].append(prec)
    plt.figure(figsize=(16, 7))
    for k, seq in enumerate(SEQUENCES):
        plt.subplot(2, 4, k + 1)
        for name in DESCRIPTORS.keys():
            plt.plot(range(2, 7), precs[(seq, name)], marker='o', label=name)
        plt.title(f"{seq} ({CHANGE[seq]})")
        plt.ylim(0, 1.1)
        plt.xlabel("image")
        plt.legend()
    plt.tight_layout()
    plt.savefig(f"../results/{out_name}.png")
    plt.show()
run_precision("precision")