# task 3 - playlist recommender, sequential rewritten as functional
from tensorflow import keras
from tensorflow.keras import layers

# old sequential version was something like:
# model = keras.Sequential([layers.Dense(16, activation='relu', input_shape=(5,)),
#                            layers.Dense(1, activation='sigmoid')])

# functional version, easier to extend later
inputs = keras.Input(shape=(5,), name="playlist_features")
x = layers.Dense(16, activation='relu')(inputs)
output = layers.Dense(1, activation='sigmoid')(x)

model = keras.Model(inputs=inputs, outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy')
model.summary()
