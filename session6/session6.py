import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

# Q1 - single layer forward pass
X = np.array([0.5, 0.1, 0.2])
W = np.array([0.4, 0.3, 0.6])

z = np.dot(X, W)
out = sigmoid(z)
print("Q1 single layer output:", out)


# Q2 - two layer network
X2 = np.array([0.5, 0.1, 0.2])
W1 = np.random.randn(3, 4)   # input -> hidden (4 neurons)
W2 = np.random.randn(4, 1)   # hidden -> output

hidden = relu(np.dot(X2, W1))
output = sigmoid(np.dot(hidden, W2))
print("Q2 hidden activations:", hidden)
print("Q2 final output:", output)


# Q3 - visualize activations
fig, axs = plt.subplots(1, 3, figsize=(10, 3))
axs[0].bar(range(len(X2)), X2)
axs[0].set_title("Input")
axs[1].bar(range(len(hidden)), hidden)
axs[1].set_title("Hidden (ReLU)")
axs[2].bar(range(len(output)), output)
axs[2].set_title("Output (Sigmoid)")
plt.tight_layout()
plt.savefig("layer_activations.png")
plt.show()


# Q4 - batch forward pass, 3 layer network
inputs = np.array([
    [0.2, 0.5, 0.1],
    [0.9, 0.1, 0.4],
    [0.3, 0.3, 0.3]
])

Wa = np.random.randn(3, 5)   # input -> hidden1
Wb = np.random.randn(5, 4)   # hidden1 -> hidden2
Wc = np.random.randn(4, 1)   # hidden2 -> output

h1 = relu(np.dot(inputs, Wa))
h2 = relu(np.dot(h1, Wb))
out_final = sigmoid(np.dot(h2, Wc))

print("Q4 batch outputs:")
print(out_final)
