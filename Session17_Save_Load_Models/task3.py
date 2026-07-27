# task 3 - model checkpointing
from tensorflow import keras
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras import layers
import numpy as np

X = np.random.rand(200, 10)
y = np.random.randint(0, 2, 200)

model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(10,)),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

checkpoint = ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_accuracy')
model.fit(X, y, epochs=10, validation_split=0.2, callbacks=[checkpoint], verbose=0)
print("best model saved to best_model.h5")
