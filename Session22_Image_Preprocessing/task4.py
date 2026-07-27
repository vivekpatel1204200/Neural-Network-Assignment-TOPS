# task 4 - brightness increase/decrease
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import matplotlib.pyplot as plt
import numpy as np

img = load_img("selfie.jpg")
img_array = np.expand_dims(img_to_array(img), 0)

bright_gen = ImageDataGenerator(brightness_range=[1.4, 1.4])
dark_gen = ImageDataGenerator(brightness_range=[0.6, 0.6])

bright_img = next(bright_gen.flow(img_array, batch_size=1))[0].astype('uint8')
dark_img = next(dark_gen.flow(img_array, batch_size=1))[0].astype('uint8')

fig, axs = plt.subplots(1, 3, figsize=(9, 3))
axs[0].imshow(img)
axs[0].set_title("original")
axs[1].imshow(bright_img)
axs[1].set_title("brightened")
axs[2].imshow(dark_img)
axs[2].set_title("darkened")
plt.savefig("brightness_compare.png")
plt.show()
