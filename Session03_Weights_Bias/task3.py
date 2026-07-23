# task 3
# comparing weight initialization methods

import numpy as np

n = 10

# 1. all zeros
zeros_init = [0] * n
print("zeros:", zeros_init)

# 2. random between -1 and 1
random_init = np.random.uniform(-1, 1, n)
print("random:", random_init)

# 3. xavier init (mean 0, std = 1/sqrt(n))
xavier_init = np.random.normal(0, 1/np.sqrt(n), n)
print("xavier:", xavier_init)
