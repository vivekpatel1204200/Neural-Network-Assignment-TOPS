import numpy as np
import tensorflow as tf
from tensorflow import keras

# Q1 - simple 2 layer network
model = keras.Sequential([
    keras.layers.Dense(4, activation='relu', input_shape=(3,)),
    keras.layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='sgd', loss='mse')
model.summary()


# Q2 - weights before/after one training step
X_dummy = np.array([[0.2, 0.5, 0.1]])
y_dummy = np.array([[1]])

weights_before = model.layers[0].get_weights()[0]
print("Weights before:")
print(weights_before)

model.fit(X_dummy, y_dummy, epochs=1, verbose=0)

weights_after = model.layers[0].get_weights()[0]
print("Weights after:")
print(weights_after)


# Q3 - manual chain rule for single neuron
x, w, b, y_target = 2, 0.5, 1, 1

z = w * x + b
a = 1 / (1 + np.exp(-z))          # sigmoid
loss = (a - y_target) ** 2

dloss_da = 2 * (a - y_target)
da_dz = a * (1 - a)
dz_dw = x

dloss_dw = dloss_da * da_dz * dz_dw
print("Q3 gradient of loss wrt w:", dloss_dw)


# Q4 - vanishing gradient simulation
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

val = 0.9
for i in range(10):
    val = sigmoid(val)
print("Q4 value after 10 sigmoid layers:", val)


# Q5 - exploding gradients (large weight init)
np.random.seed(1)
layers = 10
val5 = 1.0
for i in range(layers):
    w_large = np.random.uniform(5, 10)  # large weight
    val5 = val5 * w_large
print("Q5 value after 10 layers with large weights:", val5)
# explanation: with large weights, each layer multiplies the gradient
# by a big number, so it grows exponentially instead of shrinking -
# this is the exploding gradient problem, opposite of vanishing gradient
