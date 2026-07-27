# task 4 - skip connection for ipl score predictor
from tensorflow import keras
from tensorflow.keras import layers

inputs = keras.Input(shape=(4,), name="match_features")

hidden = layers.Dense(4, activation='relu')(inputs)
skip = layers.Add()([inputs, hidden])  # skip connection, input added directly

output = layers.Dense(1, activation='linear')(skip)

model = keras.Model(inputs=inputs, outputs=output)
model.compile(optimizer='adam', loss='mse')
model.summary()
