# task 4
# dying relu problem

import numpy as np

def relu(x):
    return np.maximum(0, x)

negative_inputs = np.array([-5, -3, -1, -0.5, -10])
outputs = relu(negative_inputs)

print("inputs: ", negative_inputs)
print("outputs:", outputs)

# all negative inputs give output 0
# if a neuron always gets negative input, it always outputs 0
# and gradient also becomes 0, so that neuron basically stops learning
# this is called dying relu
