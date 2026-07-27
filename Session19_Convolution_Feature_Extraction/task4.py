# task 4 - edge detection vs blur filter
import numpy as np

matrix = np.random.randint(0, 10, (5, 5))

edge_kernel = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
])
blur_kernel = np.ones((3, 3)) / 9

def convolve(matrix, kernel):
    out_size = matrix.shape[0] - kernel.shape[0] + 1
    output = np.zeros((out_size, out_size))
    for i in range(out_size):
        for j in range(out_size):
            region = matrix[i:i+3, j:j+3]
            output[i, j] = np.sum(region * kernel)
    return output

edge_output = convolve(matrix, edge_kernel)
blur_output = convolve(matrix, blur_kernel)

print("edge detection:\n", edge_output)
print("blur:\n", blur_output)
