import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Input

# Q1 - verify install
print("TF version:", tf.__version__)


# Q2 - sequential model
model2 = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=(10,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
model2.summary()


# Q3 - functional API model
inp = Input(shape=(10,))
x = layers.Dense(20, activation='relu')(inp)
out = layers.Dense(1)(x)
model3 = Model(inputs=inp, outputs=out)
model3.summary()
print("Q3 total params:", model3.count_params())


# Q4 - check device
print("Q4 available devices:", tf.config.list_physical_devices())
gpus = tf.config.list_physical_devices('GPU')
print("Using GPU" if gpus else "Using CPU")


# Q5 - two input model (age + songs listened -> premium likelihood)
age_input = Input(shape=(1,), name="age")
songs_input = Input(shape=(1,), name="songs_listened")

merged = layers.Concatenate()([age_input, songs_input])
h = layers.Dense(8, activation='relu')(merged)
output = layers.Dense(1, activation='sigmoid')(h)

model5 = Model(inputs=[age_input, songs_input], outputs=output)
model5.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model5.summary()
