# task 1 - try different layers/neurons on mnist
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 784).astype("float32") / 255

# try 1: one hidden layer, 32 neurons
model1 = keras.Sequential([
    layers.Dense(32, activation='relu', input_shape=(784,)),
    layers.Dense(10, activation='softmax')
])

# try 2: two hidden layers, 64 and 32 neurons
model2 = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(784,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(10, activation='softmax')
])

for name, m in [("model1", model1), ("model2", model2)]:
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    h = m.fit(x_train, y_train, epochs=3, validation_split=0.1, verbose=0)
    print(name, "val_accuracy:", h.history['val_accuracy'][-1])
