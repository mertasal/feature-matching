import numpy as np
from filters import gaussian_blur, max_filter

def build_gaussian_pyramid(gray, num_octaves=4, s=3, sigma0=1.6):
    if gray.ndim != 2:
        raise ValueError("Input image must be grayscale")
    k = 2 ** (1 / s)
    pyramid = []
    base = gaussian_blur(gray, sigma=np.sqrt(sigma0**2 - (0.5)**2))
    for o in range(num_octaves):
        octave= [base]
        for i in range(1, s + 3):
            sigma_prev = sigma0 * (k ** (i - 1))
            sigma_curr = sigma0 * (k ** i)
            sigma_diff = np.sqrt(sigma_curr**2 - sigma_prev**2)
            blurred = gaussian_blur(octave[-1], sigma=sigma_diff)
            octave.append(blurred)
        pyramid.append(octave)
        base = octave[s][::2, ::2]  # Downsample by a factor of 2
    return pyramid

def build_dog_pyramid(gaussian_pyramid):
    dog_pyramid = []
    for octave in gaussian_pyramid:
        dog_octave = []
        for i in range(len(octave)-1):
            dog = octave[i+1] - octave[i]
            dog_octave.append(dog)
        dog_pyramid.append(dog_octave)
    return dog_pyramid

