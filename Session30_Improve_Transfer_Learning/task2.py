# task 2 - vgg16 feature extraction on sneaker images
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

model = VGG16(weights='imagenet', include_top=False, pooling='avg')

sneaker_dir = 'sneaker_images'
features = []
for fname in os.listdir(sneaker_dir)[:30]:
    img = load_img(os.path.join(sneaker_dir, fname), target_size=(224,224))
    arr = img_to_array(img)
    arr = preprocess_input(np.expand_dims(arr, 0))
    feat = model.predict(arr)
    features.append(feat[0])

features = np.array(features)
np.save('sneaker_features.npy', features)
print("saved features shape:", features.shape)
