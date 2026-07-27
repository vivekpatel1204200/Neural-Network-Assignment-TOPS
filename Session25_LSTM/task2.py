# task 2 - vanishing gradient demo in basic rnn
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

X = np.random.randint(0, 2, (1, 20, 1)).astype('float32')
y = np.array([[1]], dtype='float32')

model = keras.Sequential([
    layers.SimpleRNN(8, input_shape=(20, 1))
])

with tf.GradientTape() as tape:
    out = model(X)
    loss = tf.reduce_mean((out - y) ** 2)

grads = tape.gradient(loss, model.trainable_variables)
for g in grads:
    print("gradient mean:", tf.reduce_mean(tf.abs(g)).numpy())
# gradients for weights tied to earlier time steps tend to be much smaller
