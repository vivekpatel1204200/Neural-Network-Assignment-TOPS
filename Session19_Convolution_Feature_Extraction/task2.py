# task 2 - convolution with stride
import numpy as np

def apply_stride_convolution(input_matrix, kernel, stride):
    h, w = input_matrix.shape
    kh, kw = kernel.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            row = i * stride
            col = j * stride
            region = input_matrix[row:row+kh, col:col+kw]
            output[i, j] = np.sum(region * kernel)
    return output

matrix = np.random.randint(0, 10, (6, 6))
kernel = np.ones((3, 3))
result = apply_stride_convolution(matrix, kernel, stride=2)
print(result)
