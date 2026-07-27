# task 1 - max pooling 2x2 stride 2
import numpy as np

image = np.random.randint(0, 255, (6, 6))

def max_pool(img, size=2, stride=2):
    h, w = img.shape
    out = np.zeros((h // stride, w // stride))
    for i in range(0, h, stride):
        for j in range(0, w, stride):
            region = img[i:i+size, j:j+size]
            out[i//stride, j//stride] = np.max(region)
    return out

pooled = max_pool(image)
print("original:\n", image)
print("pooled:\n", pooled)
