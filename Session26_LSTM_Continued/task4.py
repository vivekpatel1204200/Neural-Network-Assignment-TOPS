# task 4 - switch lstm to gru, compare
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import time

prices = np.array([1200, 1180, 1210, 1195, 1220, 1230, 1215, 1240, 1250, 1245])
X = prices[:-1].reshape(1, -1, 1)
y = prices[-1:].reshape(1, 1)

# lstm
lstm_model = keras.Sequential([layers.LSTM(16, input_shape=(X.shape[1],1)), layers.Dense(1)])
lstm_model.compile(optimizer='adam', loss='mse')
start = time.time()
lstm_model.fit(X, y, epochs=10, verbose=0)
lstm_time = time.time() - start

# gru
gru_model = keras.Sequential([layers.GRU(16, input_shape=(X.shape[1],1)), layers.Dense(1)])
gru_model.compile(optimizer='adam', loss='mse')
start = time.time()
gru_model.fit(X, y, epochs=10, verbose=0)
gru_time = time.time() - start

print("lstm time:", lstm_time, "prediction:", lstm_model.predict(X))
print("gru time:", gru_time, "prediction:", gru_model.predict(X))
# gru is usually a bit faster since it has fewer gates than lstm
