import numpy as np

# Features: [review_length, num_exclamation_marks]
X = np.array([
    [50, 0],   # negative
    [10, 3],   # positive
    [80, 0],   # negative
    [15, 4],   # positive
    [60, 1],   # negative
    [20, 5],   # positive
])
y = np.array([0, 1, 0, 1, 0, 1])

weights = np.zeros(2)
bias = 0
lr = 0.01

def step(x):
    return 1 if x >= 0 else 0

for epoch in range(20):
    for xi, target in zip(X, y):
        z = np.dot(xi, weights) + bias
        pred = step(z)
        error = target - pred
        weights += lr * error * xi
        bias += lr * error

print("Final weights:", weights)
print("Final bias:", bias)

for xi in X:
    z = np.dot(xi, weights) + bias
    print(xi, "->", step(z))
