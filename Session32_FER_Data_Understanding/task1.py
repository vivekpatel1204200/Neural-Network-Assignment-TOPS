# task 1 - load fer2013, check size and classes
import pandas as pd

df = pd.read_csv('fer2013.csv')

print("total samples:", len(df))
print("unique emotion classes:", df['emotion'].unique())
