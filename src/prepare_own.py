import cv2
from image_utils import load_image

SOURCES = ["IMG_2758.jpeg", "IMG_2759.jpeg", "IMG_2760.jpeg"]
PREFIX = "kilim"
MAX_SIDE = 1024

for k, src in enumerate(SOURCES, 1):
    img = load_image(f"../data/own/{src}")
    h, w = img.shape[:2]
    print(f"width: {w}, height: {h}")
    scale = MAX_SIDE / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    small = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(f"../data/own/{PREFIX}_{k}.png", small)
    if not ok:
        print(f"Failed to save {PREFIX}_{k}.png")

for k in range(1, len(SOURCES) + 1):
    img = load_image(f"../data/own/{PREFIX}_{k}.png")
    h, w = img.shape[:2]
    print(f"width: {w}, height: {h}")