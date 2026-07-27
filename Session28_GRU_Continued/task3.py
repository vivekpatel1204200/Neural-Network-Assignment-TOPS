# task 3 - lstm model on same data, compare time
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import time

prices = np.array([150, 152, 149, 151, 155, 158, 157, 160, 162, 159, 161, 163])

def make_sequences(data, window=5):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X).reshape(-1, window, 1), np.array(y)

X, y = make_sequences(prices, window=5)

gru_model = keras.Sequential([layers.GRU(16, input_shape=(5,1)), layers.Dense(1)])
gru_model.compile(optimizer='adam', loss='mse')
start = time.time()
gru_model.fit(X, y, epochs=10, verbose=0)
gru_time = time.time() - start

lstm_model = keras.Sequential([layers.LSTM(16, input_shape=(5,1)), layers.Dense(1)])
lstm_model.compile(optimizer='adam', loss='mse')
start = time.time()
lstm_model.fit(X, y, epochs=10, verbose=0)
lstm_time = time.time() - start

print("gru time:", gru_time)
print("lstm time:", lstm_time)
