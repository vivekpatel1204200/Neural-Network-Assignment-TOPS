# task 2 - different batch sizes and epochs
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist
import time

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 784).astype("float32") / 255

batch_sizes = [16, 32, 64]
epoch_list = [5, 10]

for bs in batch_sizes:
    for ep in epoch_list:
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(784,)),
            layers.Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        start = time.time()
        h = model.fit(x_train, y_train, batch_size=bs, epochs=ep, validation_split=0.1, verbose=0)
        duration = time.time() - start
        print(f"batch={bs} epochs={ep} time={duration:.1f}s val_acc={h.history['val_accuracy'][-1]:.3f}")
