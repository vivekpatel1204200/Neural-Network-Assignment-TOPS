# task 3 - add zero padding before convolution
import numpy as np

def convolve_with_padding(input_matrix, kernel, padding=1):
    padded = np.pad(input_matrix, padding, mode='constant', constant_values=0)
    h, w = padded.shape
    kh, kw = kernel.shape
    out_h = h - kh + 1
    out_w = w - kw + 1
    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)
    return output

matrix = np.random.randint(0, 10, (5, 5))
kernel = np.ones((3, 3))
result = convolve_with_padding(matrix, kernel, padding=1)
print(result)
