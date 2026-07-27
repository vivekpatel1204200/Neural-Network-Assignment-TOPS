# task 1 - save music genre model
import joblib
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# dummy training data: audio features -> genre
X = np.random.rand(100, 5)
y = np.random.choice(['Pop', 'Rock', 'Classical'], 100)

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, 'genre_model.pkl')
print("model saved")
