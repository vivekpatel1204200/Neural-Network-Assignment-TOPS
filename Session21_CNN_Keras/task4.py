# task 4 - compile and train on random cifar-like data
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

model = keras.Sequential()
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Flatten())
model.add(layers.Dense(10, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

x_dummy = np.random.rand(100, 32, 32, 3)
y_dummy = keras.utils.to_categorical(np.random.randint(0, 10, 100), 10)

model.fit(x_dummy, y_dummy, epochs=5, verbose=1)
