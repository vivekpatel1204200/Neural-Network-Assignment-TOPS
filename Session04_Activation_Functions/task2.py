# task 2
# plotting sigmoid, tanh, relu

import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-10, 10, 200)

sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)
relu = np.maximum(0, x)

plt.plot(x, sigmoid, label="sigmoid")
plt.plot(x, tanh, label="tanh")
plt.plot(x, relu, label="relu")
plt.legend()
plt.title("Activation Functions")
plt.xlabel("x")
plt.ylabel("output")
plt.grid(True)
plt.savefig("activation_plot.png")
plt.show()
