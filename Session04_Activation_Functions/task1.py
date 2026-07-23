# task 1
# basic activation functions

import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def tanh(x):
    return math.tanh(x)

def relu(x):
    return max(0, x)

# quick test
print(sigmoid(2))
print(tanh(2))
print(relu(-3))
