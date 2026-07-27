# task 3 - train baseline cnn, print accuracy per epoch
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory('fashion_dataset', target_size=(128,128),
                                         batch_size=8, class_mode='sparse', subset='training')
val_gen = datagen.flow_from_directory('fashion_dataset', target_size=(128,128),
                                       batch_size=8, class_mode='sparse', subset='validation')

model = keras.models.load_model('baseline_cnn.h5') if False else None
# (reuse the model built in task2.py here)

from tensorflow.keras import layers
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(3, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=5)
