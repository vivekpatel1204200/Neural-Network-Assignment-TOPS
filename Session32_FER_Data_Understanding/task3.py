# task 3 - convert pixel string to image array
import numpy as np

def pixels_to_image(pixel_string, size=48):
    pixels = np.array(pixel_string.split(), dtype='float32')
    image = pixels.reshape(size, size)
    return image

sample_pixels = "70 80 82 72 58 ..."  # example pixel string from dataset
img = pixels_to_image(sample_pixels.replace("...", "").strip())
print("image shape:", img.shape)
