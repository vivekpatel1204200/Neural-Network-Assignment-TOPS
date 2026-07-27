# task 4 - fine tune resnet50, unfreeze last 10 layers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, Model
import numpy as np

base_model = ResNet50(weights='imagenet', include_top=False)

for layer in base_model.layers[:-10]:
    layer.trainable = False
for layer in base_model.layers[-10:]:
    layer.trainable = True

x = layers.GlobalAveragePooling2D()(base_model.output)
output = layers.Dense(2, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

x_dummy = np.random.rand(20, 224, 224, 3)
y_dummy = np.eye(2)[np.random.randint(0, 2, 20)]

history = model.fit(x_dummy, y_dummy, epochs=2, verbose=1)
print("final training accuracy:", history.history['accuracy'][-1])
