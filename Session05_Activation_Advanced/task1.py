# task 1
# leaky relu

import numpy as np

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

test_vals = np.array([-5, -2, -1, 0, 1, 2, 5])
print(leaky_relu(test_vals))
