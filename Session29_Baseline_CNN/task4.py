# task 4 - evaluate on unseen test images, show misclassified
from tensorflow import keras
import numpy as np
import os
from tensorflow.keras.preprocessing import image

model = keras.models.load_model('baseline_cnn.h5')
class_names = ['bag', 'shoe', 't_shirt']  # alphabetical order like flow_from_directory

test_dir = 'test_images'
for fname in os.listdir(test_dir):
    img = image.load_img(os.path.join(test_dir, fname), target_size=(128,128))
    img_array = np.expand_dims(image.img_to_array(img)/255.0, axis=0)
    pred = model.predict(img_array)
    pred_class = class_names[np.argmax(pred)]
    actual_class = fname.split('_')[0]  # assuming filenames like "shoe_1.jpg"
    status = "correct" if pred_class == actual_class else "MISCLASSIFIED"
    print(fname, "-> predicted:", pred_class, "actual:", actual_class, status)
