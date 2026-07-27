# task 2 - simple rnn cell from scratch
import numpy as np

def rnn_cell(x, h_prev, W, U, b):
    return np.tanh(np.dot(W, x) + np.dot(U, h_prev) + b)

sequence = [120, 150, 90, 200, 175]  # spotify plays per day

W = 0.5
U = 0.3
b = 0.1
h = 0  # h_0

for x in sequence:
    h = rnn_cell(x, h, W, U, b)
    print("hidden state:", h)

print("final hidden state:", h)
