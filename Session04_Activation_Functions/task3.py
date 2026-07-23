# task 3
# checking vanishing gradient problem in sigmoid

import numpy as np

x = np.linspace(-10, 10, 21)
sig = 1 / (1 + np.exp(-x))
grad = sig * (1 - sig)  # derivative of sigmoid

for xi, g in zip(x, grad):
    print("x =", xi, " gradient =", round(g, 5))

# notice how gradient becomes really small (close to 0) when x is very
# negative or very positive (like x = -10 or x = 10)
# thats the vanishing gradient problem, network stops learning at those points
