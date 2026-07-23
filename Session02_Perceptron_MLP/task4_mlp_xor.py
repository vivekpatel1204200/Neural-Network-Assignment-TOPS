import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return x * (1 - x)

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

np.random.seed(1)
W1 = np.random.uniform(-1, 1, (2, 4))   # input(2) -> hidden(4)
b1 = np.zeros((1, 4))
W2 = np.random.uniform(-1, 1, (4, 1))   # hidden(4) -> output(1)
b2 = np.zeros((1, 1))

lr = 0.5

for epoch in range(10000):
    # forward propagation
    hidden = sigmoid(np.dot(X, W1) + b1)
    output = sigmoid(np.dot(hidden, W2) + b2)

    # backpropagation
    error = y - output
    d_output = error * sigmoid_deriv(output)
    d_hidden = d_output.dot(W2.T) * sigmoid_deriv(hidden)

    W2 += hidden.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr
    W1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

print("Final output after training:")
print(output.round(3))
