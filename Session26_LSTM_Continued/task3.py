# task 3 - predict and compare with actual
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

prices = np.array([1200, 1180, 1210, 1195, 1220, 1230, 1215, 1240, 1250, 1245])
X = prices[:-1].reshape(1, -1, 1)
y_actual = prices[-1]

model = keras.Sequential([
    layers.LSTM(16, input_shape=(X.shape[1], 1)),
    layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, prices[-1:].reshape(1,1), epochs=10, verbose=0)

prediction = model.predict(X)
print("predicted:", prediction[0][0])
print("actual:", y_actual)
