# task 2 - load model and predict
from tensorflow import keras
import numpy as np

model = keras.models.load_model('sentiment_model.h5')

new_reviews = np.random.rand(3, 10)  # 3 sample reviews, already vectorized
predictions = model.predict(new_reviews)

for i, p in enumerate(predictions):
    label = "positive" if p[0] > 0.5 else "negative"
    print(f"review {i+1}: {label} (score={p[0]:.2f})")
