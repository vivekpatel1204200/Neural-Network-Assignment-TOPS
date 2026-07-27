# task 2 - average pooling function
import numpy as np

def average_pooling_2x2(image):
    h, w = image.shape
    out = np.zeros((h // 2, w // 2))
    for i in range(0, h, 2):
        for j in range(0, w, 2):
            region = image[i:i+2, j:j+2]
            out[i//2, j//2] = np.mean(region)
    return out

image = np.random.randint(0, 255, (6, 6))
print(average_pooling_2x2(image))
