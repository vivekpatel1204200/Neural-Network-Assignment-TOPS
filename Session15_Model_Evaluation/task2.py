# task 2 - intentionally overfit on small subset
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import fashion_mnist

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_small = x_train[:500].reshape(-1, 784).astype("float32") / 255
y_small = y_train[:500]

model = keras.Sequential([
    layers.Dense(256, activation='relu', input_shape=(784,)),
    layers.Dense(256, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(x_small, y_small, epochs=30, validation_split=0.2, verbose=0)

# signs of overfitting from the curves:
# 1. training loss keeps going down but validation loss starts going up
# 2. training accuracy reaches close to 100% while validation accuracy stays low/flat
