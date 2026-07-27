# task 2 - zomato multi output, delivery time + rating
from tensorflow import keras
from tensorflow.keras import layers

order_input = keras.Input(shape=(2,), name="order_features")  # amount, distance

x = layers.Dense(16, activation='relu')(order_input)
x = layers.Dense(8, activation='relu')(x)

time_output = layers.Dense(1, name="delivery_time")(x)
rating_output = layers.Dense(1, activation='linear', name="delivery_rating")(x)

model = keras.Model(inputs=order_input, outputs=[time_output, rating_output])
model.compile(optimizer='adam', loss='mse')
model.summary()
