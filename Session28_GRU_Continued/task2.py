# task 2 - gru model for stock price prediction
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

prices = np.array([150, 152, 149, 151, 155, 158, 157, 160, 162, 159, 161, 163])

def make_sequences(data, window=5):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X).reshape(-1, window, 1), np.array(y)

X, y = make_sequences(prices, window=5)

model = keras.Sequential([
    layers.GRU(16, input_shape=(5, 1)),
    layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=10, verbose=1)
