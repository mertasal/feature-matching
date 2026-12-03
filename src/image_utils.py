import cv2
import matplotlib.pyplot as plt
import numpy as np

def load_image(path):
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Image at path {path} could not be loaded.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def to_grayscale(image):
    if image is None:
        raise ValueError("Image cannot be None")
    if image.ndim == 2:
        return image.astype(np.float32) / 255.0
    image=image.astype(np.float32)
    gray_image = 0.2989 * image[:, :, 0] + 0.5870 * image[:, :, 1] + 0.1140 * image[:, :, 2] #0.2989R + 0.5870G + 0.1140B
    return gray_image / 255.0

def resize_image(image, max_side=1024):
    if image is None:
        raise ValueError("Image cannot be None")
    if image.ndim != 2:
        print("Image is not grayscale. Converting to grayscale.")
        image = to_grayscale(image)
    height, width = image.shape[:2]
    if max(height, width) > max_side:
        scale = max_side / float(max(height, width))
        new_height = int(height * scale)
        new_width = int(width * scale)
        ys = np.arange(new_height) / scale
        xs = np.arange(new_width) / scale
        Y, X = np.meshgrid(ys, xs, indexing='ij')
        y0 = np.floor(Y).astype(int)
        x0 = np.floor(X).astype(int)
        y1 = y0 + 1
        x1 = x0 + 1
        y1 = np.clip(y1, 0, height - 1)
        x1 = np.clip(x1, 0, width - 1)
        y0 = np.clip(y0, 0, height - 1)
        x0 = np.clip(x0, 0, width - 1)
        dy = Y - y0
        dx = X - x0
        A = image[y0, x0]
        B = image[y0, x1]
        C = image[y1, x0]
        D = image[y1, x1]
        image = (A * (1 - dx) * (1 - dy) +
                 B * dx * (1 - dy) +
                 C * (1 - dx) * dy +
                 D * dx * dy)
        return image,scale
    return image,1.0

def draw_points(image, points, path):
    if image is None:
        raise ValueError("Image cannot be None")
    if image.ndim != 2:
        print("Image is not grayscale. Converting to grayscale.")
        image = to_grayscale(image)
    if points is None or len(points) == 0:
        print("No points to draw.")
        points = []
    image =(image*255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for point in points:
        cv2.circle(image, (int(point[1]), int(point[0])), 5, (255, 0, 0), -1)
    cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
