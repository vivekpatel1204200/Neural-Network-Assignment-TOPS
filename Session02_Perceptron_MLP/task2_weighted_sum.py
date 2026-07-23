import numpy as np

def perceptron_output(inputs, weights, bias):
    z = np.dot(inputs, weights) + bias
    return 1 if z >= 0 else 0

test_cases = [
    (np.array([1, 0]), np.array([0.5, -0.3]), 0.1),
    (np.array([0, 1]), np.array([0.2, 0.4]), -0.1),
    (np.array([1, 1]), np.array([0.6, 0.6]), -1.0),
]

for inputs, weights, bias in test_cases:
    result = perceptron_output(inputs, weights, bias)
    print(f"inputs={inputs}, weights={weights}, bias={bias} -> output={result}")
