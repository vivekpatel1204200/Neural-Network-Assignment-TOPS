# task 3 - fine tune resnet50, glasses vs no glasses
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

for layer in base_model.layers[:-20]:
    layer.trainable = False
for layer in base_model.layers[-20:]:
    layer.trainable = True

output = layers.Dense(1, activation='sigmoid')(base_model.output)
model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
train_gen = datagen.flow_from_directory('glasses_dataset', target_size=(224,224),
                                         class_mode='binary', subset='training')
val_gen = datagen.flow_from_directory('glasses_dataset', target_size=(224,224),
                                       class_mode='binary', subset='validation')

model.fit(train_gen, validation_data=val_gen, epochs=5)
