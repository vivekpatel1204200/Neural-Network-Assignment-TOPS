# task 1 - prepare stock price sequence for gru
import numpy as np

# fake closing prices for demo (10 days)
prices = np.array([150, 152, 149, 151, 155, 158, 157, 160, 162, 159, 161, 163])

def make_sequences(data, window=10):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(data[i+window])
    return np.array(X).reshape(-1, window, 1), np.array(y)

X, y = make_sequences(prices, window=10)
print("X shape:", X.shape)
print("y shape:", y.shape)
