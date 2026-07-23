import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Features: [average_rating, num_recent_reviews]
X = np.array([
    [4.5, 120],
    [3.0, 10],
    [4.8, 200],
    [2.5, 5],
])

np.random.seed(1)
W1 = np.random.uniform(-1, 1, (2, 4))
b1 = np.zeros((1, 4))
W2 = np.random.uniform(-1, 1, (4, 1))
b2 = np.zeros((1, 1))

# normalize inputs (simple scaling so large review counts don't dominate)
X_norm = X / X.max(axis=0)

hidden = sigmoid(np.dot(X_norm, W1) + b1)
output = sigmoid(np.dot(hidden, W2) + b2)

for i, row in enumerate(X):
    print(f"restaurant {i+1} rating={row[0]}, reviews={row[1]} -> trending_score={output[i][0]:.3f}")
