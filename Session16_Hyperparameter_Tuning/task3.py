# task 3 - compare optimizers
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 784).astype("float32") / 255

optimizers = ['sgd', 'adam', 'rmsprop']

plt.figure()
for opt in optimizers:
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(784,)),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    h = model.fit(x_train, y_train, epochs=5, validation_split=0.1, verbose=0)
    plt.plot(h.history['val_loss'], label=opt)

plt.legend()
plt.title("optimizer comparison, val loss")
plt.savefig("optimizer_comparison.png")
plt.show()
