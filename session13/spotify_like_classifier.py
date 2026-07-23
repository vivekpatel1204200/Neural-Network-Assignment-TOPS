import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Q1, Q2, Q3 - model definition + compile
model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(2,)),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


# Q4 - simulated dataset and training
np.random.seed(0)
listening_time = np.random.uniform(0, 300, 100)
liked_genre_score = np.random.uniform(0, 1, 100)
X = np.column_stack((listening_time, liked_genre_score))
y = np.random.randint(0, 2, 100)

hist = model.fit(X, y, epochs=20, verbose=0)
print("Q4 final training accuracy:", hist.history['accuracy'][-1])


# Q5 - early stopping on validation loss
X_val = np.column_stack((
    np.random.uniform(0, 300, 20),
    np.random.uniform(0, 1, 20)
))
y_val = np.random.randint(0, 2, 20)

early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
hist2 = model.fit(X, y, epochs=50, validation_data=(X_val, y_val),
                   callbacks=[early_stop], verbose=0)
print("Q5 epochs run before stopping:", len(hist2.history['loss']))
