# task 2 - check class imbalance
import pandas as pd

df = pd.read_csv('fer2013.csv')

class_counts = df['emotion'].value_counts()
print(class_counts)
# clearly shows which emotions have way fewer samples than others
