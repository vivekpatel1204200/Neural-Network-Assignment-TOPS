# task 4 - conv layer + max pool combined
import numpy as np

image = np.random.randint(0, 10, (5, 5))
edge_kernel = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
])

# conv step
out_size = 5 - 3 + 1
conv_output = np.zeros((out_size, out_size))
for i in range(out_size):
    for j in range(out_size):
        region = image[i:i+3, j:j+3]
        conv_output[i, j] = np.sum(region * edge_kernel)

print("after conv:\n", conv_output)

# pooling step, using 2x2 on the 3x3 conv output (only takes top-left 2x2)
def max_pool(img):
    h, w = img.shape
    out = np.zeros((h//2, w//2))
    for i in range(0, h-1, 2):
        for j in range(0, w-1, 2):
            out[i//2, j//2] = np.max(img[i:i+2, j:j+2])
    return out

pooled_output = max_pool(conv_output)
print("after pooling:\n", pooled_output)
