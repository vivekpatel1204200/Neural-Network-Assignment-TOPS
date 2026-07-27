# task 4 - normalize pixels + train/val/test split
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv('fer2013.csv')

images = np.array([np.array(p.split(), dtype='float32').reshape(48,48) for p in df['pixels']])
images = images / 255.0  # normalize to [0,1]
labels = df['emotion'].values

# 80-10-10 split
X_train, X_temp, y_train, y_temp = train_test_split(images, labels, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print("train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)
