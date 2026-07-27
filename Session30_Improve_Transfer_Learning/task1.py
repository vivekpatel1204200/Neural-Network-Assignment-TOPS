# task 1 - augmentation on food images
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import matplotlib.pyplot as plt
import numpy as np

datagen = ImageDataGenerator(rotation_range=25, horizontal_flip=True, zoom_range=0.2)

img = load_img('food_dataset/pizza/pizza1.jpg')
img_array = np.expand_dims(img_to_array(img), 0)

gen = datagen.flow(img_array, batch_size=1)

fig, axs = plt.subplots(1, 5, figsize=(15,3))
for i in range(5):
    batch = next(gen)
    axs[i].imshow(batch[0].astype('uint8'))
plt.savefig("augmented_food.png")
plt.show()
