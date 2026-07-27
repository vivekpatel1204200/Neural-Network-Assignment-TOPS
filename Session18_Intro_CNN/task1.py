# task 1 - image as numpy array
from PIL import Image
import numpy as np

img = Image.open('cricketer.jpg')  # replace with your own image path
img_array = np.array(img)

print("shape:", img_array.shape)
# shape is usually (height, width, channels) like (224, 224, 3) for rgb
