# task 5 - mobilenetv2 transfer learning (ai generated + adapted)

ChatGPT generated code:

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, Model

base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
base_model.trainable = False
output = layers.Dense(3, activation='softmax')(base_model.output)
model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

My adapted version (pointed to my own headphones dataset):

from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
train_gen = datagen.flow_from_directory('headphones_dataset', target_size=(224,224),
                                         class_mode='categorical', subset='training')
val_gen = datagen.flow_from_directory('headphones_dataset', target_size=(224,224),
                                       class_mode='categorical', subset='validation')

model.fit(train_gen, validation_data=val_gen, epochs=5)

Only had to change class_mode to 'categorical' since I have 3 headphone
types, and point flow_from_directory to my own dataset folder.
