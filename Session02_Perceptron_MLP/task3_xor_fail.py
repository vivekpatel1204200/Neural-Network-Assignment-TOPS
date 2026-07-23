import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,0])

weights = np.zeros(2)
bias = 0
lr = 0.1

def step(x):
    return 1 if x >= 0 else 0

for epoch in range(100):
    for xi, target in zip(X, y):
        z = np.dot(xi, weights) + bias
        pred = step(z)
        error = target - pred
        weights += lr * error * xi
        bias += lr * error

print("Final weights:", weights, "bias:", bias)
for xi in X:
    z = np.dot(xi, weights) + bias
    print(xi, "-> predicted:", step(z))

# Explanation:
# XOR is not linearly separable - no single straight line can separate
# (0,1),(1,0) [output 1] from (0,0),(1,1) [output 0].
# A single-layer perceptron can only draw one straight decision boundary,
# so it fails to classify XOR correctly no matter how long it trains.
