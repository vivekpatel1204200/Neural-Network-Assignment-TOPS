# task 5
# scaled sigmoid, f(x) = sigmoid(a*x)

import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x, a=1):
    return 1 / (1 + np.exp(-a * x))

x = np.linspace(-10, 10, 200)

original = sigmoid(x, a=1)
scaled = sigmoid(x, a=3)   # a = 3, steeper curve

plt.plot(x, original, label="original sigmoid (a=1)")
plt.plot(x, scaled, label="scaled sigmoid (a=3)")
plt.legend()
plt.title("Original vs Scaled Sigmoid")
plt.grid(True)
plt.savefig("scaled_sigmoid.png")
plt.show()

# with higher a, the curve becomes steeper / more like a step function
