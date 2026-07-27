# task 1 - lstm layer for step count prediction
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

steps = np.array([4000, 4200, 4300, 4100, 4500, 4600, 4700, 4800])
X = steps[:-1].reshape(1, -1, 1)  # (samples, timesteps, features)
y = steps[-1:].reshape(1, 1)

model = keras.Sequential([
    layers.LSTM(16, input_shape=(X.shape[1], 1)),
    layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=20, verbose=0)

pred = model.predict(X)
print("predicted next value:", pred)
