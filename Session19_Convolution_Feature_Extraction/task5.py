# task 5 - apply custom filter on instagram photo (grayscale small array)
from PIL import Image
import numpy as np

img = Image.open('insta_photo.jpg').convert('L')  # grayscale
img = img.resize((8, 8))
img_array = np.array(img)

custom_filter = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])  # this one highlights vertical edges

out_size = 8 - 3 + 1
output = np.zeros((out_size, out_size))
for i in range(out_size):
    for j in range(out_size):
        region = img_array[i:i+3, j:j+3]
        output[i, j] = np.sum(region * custom_filter)

print("input array:\n", img_array)
print("output array:\n", output)
# this filter detects vertical edges in the photo
