# task 2 - vgg16 as feature extractor
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
import numpy as np

model = VGG16(weights='imagenet', include_top=False)

dummy_images = np.random.rand(10, 224, 224, 3) * 255
processed = preprocess_input(dummy_images)

features = model.predict(processed)
print("extracted feature shape:", features.shape)
