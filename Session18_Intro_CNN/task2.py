# task 2 - manual 2d convolution, no dl libraries
import numpy as np

image = np.random.randint(0, 10, (5, 5))
filt = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

out_size = 5 - 3 + 1  # no padding, stride 1
output = np.zeros((out_size, out_size))

for i in range(out_size):
    for j in range(out_size):
        region = image[i:i+3, j:j+3]
        output[i, j] = np.sum(region * filt)

print("image:\n", image)
print("output feature map:\n", output)
