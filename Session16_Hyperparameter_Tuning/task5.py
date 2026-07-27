# task 5 - weight initialization comparison
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 784).astype("float32") / 255

initializers = ['he_normal', 'glorot_uniform', 'random_normal']

for init in initializers:
    model = keras.Sequential([
        layers.Dense(64, activation='relu', kernel_initializer=init, input_shape=(784,)),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    h = model.fit(x_train, y_train, epochs=3, validation_split=0.1, verbose=0)
    print(init, "-> val_accuracy:", h.history['val_accuracy'][-1])
