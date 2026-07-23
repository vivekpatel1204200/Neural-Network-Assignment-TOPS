import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_train = x_train.reshape(-1, 784).astype('float32') / 255
x_test = x_test.reshape(-1, 784).astype('float32') / 255

def build_model():
    return keras.Sequential([
        layers.Dense(128, activation='relu', input_shape=(784,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

# Q1 - SGD
model1 = build_model()
model1.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
hist1 = model1.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), verbose=0)
print("Q1 SGD acc:", hist1.history['val_accuracy'][-1], "loss:", hist1.history['val_loss'][-1])


# Q2 - RMSProp
model2 = build_model()
model2.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
hist2 = model2.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), verbose=0)
print("Q2 RMSProp acc:", hist2.history['val_accuracy'][-1])


# Q3 - Adam with custom lr
model3 = build_model()
opt3 = keras.optimizers.Adam(learning_rate=0.0005)
model3.compile(optimizer=opt3, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
hist3 = model3.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test), verbose=0)
print("Q3 Adam(lr=0.0005) acc:", hist3.history['val_accuracy'][-1])


# Q4 - LR schedule with momentum optimizer
def lr_schedule(epoch, lr):
    if epoch != 0 and epoch % 2 == 0:
        return lr * 0.5
    return lr

model4 = build_model()
opt4 = keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
model4.compile(optimizer=opt4, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
lr_callback = keras.callbacks.LearningRateScheduler(lr_schedule, verbose=1)
hist4 = model4.fit(x_train, y_train, epochs=6, validation_data=(x_test, y_test),
                    callbacks=[lr_callback], verbose=0)
print("Q4 final val acc:", hist4.history['val_accuracy'][-1])


# Q5 - why Adam is preferred
# Adam combines momentum (keeps going in a consistent direction) with
# RMSProp (adapts learning rate per parameter), so it converges faster
# and needs less manual tuning than plain SGD.
# Example: in a Flipkart product recommendation model, faster and more
# stable convergence means quicker retraining cycles when new user data
# comes in, so recommendations stay fresh without slow retraining.
