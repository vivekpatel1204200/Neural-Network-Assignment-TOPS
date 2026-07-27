# task 1 - train and save model
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# dummy review dataset (features already vectorized for simplicity)
X = np.random.rand(200, 10)
y = np.random.randint(0, 2, 200)

model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(10,)),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X, y, epochs=5, verbose=0)

model.save('sentiment_model.h5')
print("model saved")
