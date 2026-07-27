# task 1 - basic convolution, no padding stride 1
import numpy as np

matrix = np.random.randint(0, 10, (5, 5))
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

out_size = 5 - 3 + 1
output = np.zeros((out_size, out_size))

for i in range(out_size):
    for j in range(out_size):
        region = matrix[i:i+3, j:j+3]
        output[i, j] = np.sum(region * kernel)

print("matrix:\n", matrix)
print("activation map:\n", output)
