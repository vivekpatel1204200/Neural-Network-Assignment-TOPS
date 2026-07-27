# task 2 - color -> grayscale -> rgb
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open("photo.jpg")
gray = img.convert("L")
back_to_rgb = gray.convert("RGB")

fig, axs = plt.subplots(1, 3, figsize=(9, 3))
axs[0].imshow(img)
axs[0].set_title("original")
axs[1].imshow(gray, cmap="gray")
axs[1].set_title("grayscale")
axs[2].imshow(back_to_rgb)
axs[2].set_title("back to rgb")
plt.savefig("gray_rgb_compare.png")
plt.show()
