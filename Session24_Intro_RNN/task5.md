# task 5 - bptt for 3 step rnn (ai generated)

Used ChatGPT, generated code:

import numpy as np

x = [1.0, 0.5, 0.8]
W, U, b = 0.5, 0.3, 0.1
h = [0]

for xi in x:
    h.append(np.tanh(W*xi + U*h[-1] + b))

# backward pass (simplified)
dh = 1.0
grads_W = []
for t in reversed(range(len(x))):
    dtanh = 1 - h[t+1]**2
    grad_w = dh * dtanh * x[t]
    grads_W.append(grad_w)
    dh = dh * dtanh * U

print(grads_W[::-1])

Description: forward pass computes hidden states step by step using
tanh. Backward pass then goes in reverse, computing gradient of loss
w.r.t weight W at each step using the chain rule, multiplying by the
tanh derivative and the previous gradient each time (this is what
causes vanishing gradient over more steps).
