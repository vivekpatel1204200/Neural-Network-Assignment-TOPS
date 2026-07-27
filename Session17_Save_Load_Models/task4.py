# task 4 - export as savedmodel format
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(10,)),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy')

model.export('sentiment_savedmodel')

# this format helps because it packages the full model (architecture, weights,
# and computation graph) in a way that can directly be served or converted
# to TFLite for web/mobile deployment.
