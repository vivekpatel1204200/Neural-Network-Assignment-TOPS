# task 1 - gru cell from scratch using numpy
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def gru_cell(x_t, h_prev, Wz, Uz, Wr, Ur, Wh, Uh):
    z = sigmoid(Wz * x_t + Uz * h_prev)      # update gate
    r = sigmoid(Wr * x_t + Ur * h_prev)      # reset gate
    h_hat = np.tanh(Wh * x_t + Uh * (r * h_prev))  # candidate hidden state
    h_t = (1 - z) * h_prev + z * h_hat
    return h_t

x_t = 0.6
h_prev = 0
Wz, Uz, Wr, Ur, Wh, Uh = 0.5, 0.3, 0.4, 0.2, 0.6, 0.3

h_t = gru_cell(x_t, h_prev, Wz, Uz, Wr, Ur, Wh, Uh)
print("next hidden state:", h_t)
