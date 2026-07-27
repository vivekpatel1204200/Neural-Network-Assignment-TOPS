# task 3 - random rotation + horizontal flip
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import matplotlib.pyplot as plt
import numpy as np

img = load_img("food_pic.jpg")
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, 0)

datagen = ImageDataGenerator(rotation_range=30, horizontal_flip=True)
gen = datagen.flow(img_array, batch_size=1)

fig, axs = plt.subplots(1, 4, figsize=(12, 3))
for i in range(4):
    batch = next(gen)
    axs[i].imshow(batch[0].astype('uint8'))
plt.savefig("augmented_images.png")
plt.show()
