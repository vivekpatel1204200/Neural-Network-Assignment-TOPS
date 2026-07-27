# task 3 - early stopping
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(monitor='val_loss', patience=3)

# model.fit(x_train, y_train, epochs=30, validation_split=0.1, callbacks=[early_stop])
# check history.epoch[-1] after training to see how many epochs it actually ran
# usually stops well before the full 30 epochs once val_loss stops improving
