# task 1 - load resnet50, check trainable layers
from tensorflow.keras.applications import ResNet50

model = ResNet50(weights='imagenet')
model.summary()

trainable_count = sum(1 for layer in model.layers if layer.trainable)
print("trainable layers by default:", trainable_count)
