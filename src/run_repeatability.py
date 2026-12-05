import numpy as np
import csv, time, matplotlib.pyplot as plt
from harris import detect_harris
from scale_space import detect_dog
from evaluate import read_homography, repeatability, image_path
from image_utils import load_image, to_grayscale

SEQUENCES = ["bark", "bikes", "boat", "graf", "leuven", "trees", "ubc", "wall"]
CHANGE = {"bark":"zoom+rotation", "bikes":"blur", "boat":"zoom+rotation", "graf":"viewpoint", "leuven":"light", "trees":"blur", "ubc":"jpeg", "wall":"viewpoint"}
DETECTORS = {"harris": detect_harris, "dog": detect_dog}
N_POINTS = 500

def harris_equal(gray):
    return detect_harris(gray, threshold_ratio=0.001, max_points=N_POINTS)

def dog_equal(gray):
    return detect_dog(gray, num_octaves=4, contrast_threshold=0.005, max_points=N_POINTS)

DETECTORS_EQUAL = {"harris": harris_equal, "dog": dog_equal}

def run_experiment(detectors, out_name):
    reps = {}
    with open(f"../results/{out_name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "change", "detector", "pair", "n1", "n2", "repeated", "repeatability", "time_ms"])
        for seq in SEQUENCES:
            grays = []
            for n in range(1, 7):
                img = load_image(image_path(seq, n))
                gray = to_grayscale(img)
                grays.append(gray)
            for name, detect in detectors.items():
                t0 = time.perf_counter()
                kps = []
                for gray in grays:
                    kp = detect(gray)
                    kps.append(kp)
                ms = (time.perf_counter() - t0) / 6 * 1000
                reps[(seq, name)] = []
                for n in range(2, 7):
                    H = read_homography(f"../data/oxford/{seq}/H1to{n}p")
                    rep, count = repeatability(kps[0], kps[n-1], H, grays[0].shape, grays[n-1].shape)
                    writer.writerow([seq, CHANGE[seq], name, f"1-{n}", len(kps[0]), len(kps[n-1]), count, round(rep, 3),round(ms, 1)])
                    print(f"{seq} {CHANGE[seq]} {name} img1 vs img{n}: repeatability {rep:.3f} ({count}) time {ms:.1f} ms")
                    reps[(seq, name)].append(rep)

    plt.figure(figsize=(16, 7))
    for k, seq in enumerate(SEQUENCES):
        plt.subplot(2, 4, k + 1)
        for name in detectors.keys():
            plt.plot(range(2, 7), reps[(seq, name)], marker='o', label=name)
        plt.title(f"{seq} ({CHANGE[seq]})")
        plt.ylim(0, 1.1)
        plt.xlabel("image")
        plt.legend()
    plt.tight_layout()
    plt.savefig(f"../results/{out_name}.png")
    plt.show()
run_experiment(DETECTORS, "repeatability")
run_experiment(DETECTORS_EQUAL, "repeatability_equal500")
