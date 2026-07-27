# task 3 - compare max vs average pooling
import numpy as np

feature_map = np.random.randint(0, 20, (4, 4))

def max_pool(img):
    out = np.zeros((2, 2))
    for i in range(0, 4, 2):
        for j in range(0, 4, 2):
            out[i//2, j//2] = np.max(img[i:i+2, j:j+2])
    return out

def avg_pool(img):
    out = np.zeros((2, 2))
    for i in range(0, 4, 2):
        for j in range(0, 4, 2):
            out[i//2, j//2] = np.mean(img[i:i+2, j:j+2])
    return out

print("feature map:\n", feature_map)
print("max pooled:\n", max_pool(feature_map))
print("avg pooled:\n", avg_pool(feature_map))

# max pooling keeps the strongest features (sharper edges/details)
# average pooling smooths things out, loses some sharp detail
