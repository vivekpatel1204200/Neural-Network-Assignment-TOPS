# task 5 - handle disgust class imbalance with oversampling
import pandas as pd

df = pd.read_csv('fer2013.csv')

# proposed method: oversample the minority class (disgust) by duplicating
# its rows in the training set until it's closer to other class counts

disgust_samples = df[df['emotion'] == 1]  # assuming label 1 = disgust
oversampled_disgust = disgust_samples.sample(n=1000, replace=True, random_state=42)

train_balanced = pd.concat([df, oversampled_disgust], ignore_index=True)
print("new disgust count:", train_balanced[train_balanced['emotion']==1].shape[0])
