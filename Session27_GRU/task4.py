# task 4 - gru model, step count prediction
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import time

steps = np.random.randint(4000, 8000, 10).astype('float32')
X = steps[:-1].reshape(1, -1, 1)
y = steps[-1:].reshape(1, 1)

model = keras.Sequential([
    layers.GRU(16, input_shape=(X.shape[1], 1)),
    layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')

start = time.time()
history = model.fit(X, y, epochs=10, verbose=0)
duration = time.time() - start

print("training time:", duration)
print("final loss:", history.history['loss'][-1])
