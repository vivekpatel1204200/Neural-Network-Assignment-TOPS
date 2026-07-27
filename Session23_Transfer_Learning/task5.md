# task 5 - inceptionv3 binary classifier (ai generated code)

Used ChatGPT, generated code:

from tensorflow.keras.applications import InceptionV3
from tensorflow.keras import layers, Model

base_model = InceptionV3(weights='imagenet', include_top=False)
base_model.trainable = False

x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dropout(0.3)(x)
output = layers.Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

Changes I had to make: had to explicitly set base_model.trainable = False
before building the model, otherwise it was training the whole base model
too which made it super slow.
