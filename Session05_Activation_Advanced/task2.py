# task 2
# parametric relu, comparing with relu and leaky relu

import numpy as np
import matplotlib.pyplot as plt

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def parametric_relu(x, a):
    return np.where(x > 0, x, a * x)

x = np.linspace(-5, 5, 200)

plt.plot(x, relu(x), label="relu")
plt.plot(x, leaky_relu(x), label="leaky relu (alpha=0.01)")
plt.plot(x, parametric_relu(x, 0.2), label="parametric relu (a=0.2)")
plt.legend()
plt.title("ReLU vs Leaky ReLU vs Parametric ReLU")
plt.grid(True)
plt.savefig("relu_comparison.png")
plt.show()
