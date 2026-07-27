# task 3 - freeze all but last 30 layers of inceptionv3
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras import layers, Model

base_model = InceptionV3(weights='imagenet', include_top=False)

for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers[-30:]:
    layer.trainable = True

x = layers.GlobalAveragePooling2D()(base_model.output)
output = layers.Dense(5, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

trainable_params = sum(p.numpy().size for p in model.trainable_weights)
print("trainable parameters:", trainable_params)
