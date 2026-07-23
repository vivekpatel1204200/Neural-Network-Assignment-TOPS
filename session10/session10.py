import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784).astype('float32') / 255
x_test = x_test.reshape(-1, 784).astype('float32') / 255

# Q1 - baseline model, no regularization
model1 = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model1.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
hist1 = model1.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), verbose=0)
print("Q1 baseline val acc:", hist1.history['val_accuracy'][-1])


# Q2 - L2 regularization
model2 = keras.Sequential([
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01), input_shape=(784,)),
    layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
    layers.Dense(10, activation='softmax', kernel_regularizer=regularizers.l2(0.01))
])
model2.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
hist2 = model2.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), verbose=0)
print("Q2 L2 val acc:", hist2.history['val_accuracy'][-1])


# Q3 - dropout
model3 = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dropout(0.5),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])
model3.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
hist3 = model3.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), verbose=0)
print("Q3 dropout val acc:", hist3.history['val_accuracy'][-1])


# Q4 - batch normalization
model4 = keras.Sequential([
    layers.Dense(128, input_shape=(784,)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dense(64),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dense(10, activation='softmax')
])
model4.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
hist4 = model4.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), verbose=0)
print("Q4 batchnorm val acc:", hist4.history['val_accuracy'][-1])


# Q5 - early stopping
model5 = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model5.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=2)
hist5 = model5.fit(x_train, y_train, epochs=20, validation_data=(x_test, y_test),
                    callbacks=[early_stop], verbose=0)
print("Q5 epochs run:", len(hist5.history['loss']))
print("Q5 final val acc:", hist5.history['val_accuracy'][-1])
