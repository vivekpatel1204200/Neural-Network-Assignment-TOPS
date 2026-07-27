# task 1 - resize images to 224x224
from PIL import Image
import os

os.makedirs("resized", exist_ok=True)
image_files = ["img1.jpg", "img2.jpg", "img3.jpg"]  # replace with your own images

for f in image_files:
    img = Image.open(f)
    resized = img.resize((224, 224))
    resized.save(f"resized/{f}")

print("done resizing")
