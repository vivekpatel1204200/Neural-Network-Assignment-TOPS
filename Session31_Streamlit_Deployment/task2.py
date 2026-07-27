# task 2 - inference pipeline
import joblib
import numpy as np

model = joblib.load('genre_model.pkl')

def predict_genre(features):
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)
    return prediction[0]

new_song_features = [0.5, 0.3, 0.8, 0.1, 0.6]
print("predicted genre:", predict_genre(new_song_features))
