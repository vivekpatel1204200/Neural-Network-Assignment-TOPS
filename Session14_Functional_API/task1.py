# task 1 - movie rating predictor, two inputs
from tensorflow import keras
from tensorflow.keras import layers

age_input = keras.Input(shape=(1,), name="age")
genre_input = keras.Input(shape=(1,), name="genre")

merged = layers.Concatenate()([age_input, genre_input])
x = layers.Dense(8, activation='relu')(merged)
output = layers.Dense(1, activation='linear')(x)  # rating 1-5

model = keras.Model(inputs=[age_input, genre_input], outputs=output)
model.compile(optimizer='adam', loss='mse')
model.summary()
