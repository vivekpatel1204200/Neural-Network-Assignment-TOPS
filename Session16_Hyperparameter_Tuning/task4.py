# task 4 - keras tuner search for neurons
import keras_tuner as kt
from tensorflow import keras
from tensorflow.keras import layers

def build_model(hp):
    model = keras.Sequential()
    units = hp.Int('units', min_value=32, max_value=256, step=32)
    model.add(layers.Dense(units, activation='relu', input_shape=(784,)))
    model.add(layers.Dense(10, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

tuner = kt.RandomSearch(build_model, objective='val_accuracy', max_trials=5)
# tuner.search(x_train, y_train, epochs=3, validation_split=0.1)
# best_hp = tuner.get_best_hyperparameters()[0]
# print("best units:", best_hp.get('units'))
