# task 4 - simulate max pooling, no dl libraries
import numpy as np

def max_pool_2x2(image):
    h, w = image.shape
    out = np.zeros((h // 2, w // 2))
    for i in range(0, h, 2):
        for j in range(0, w, 2):
            region = image[i:i+2, j:j+2]
            out[i//2, j//2] = np.max(region)
    return out

image = np.random.randint(0, 20, (6, 6))
pooled = max_pool_2x2(image)

print("original:\n", image)
print("pooled:\n", pooled)
