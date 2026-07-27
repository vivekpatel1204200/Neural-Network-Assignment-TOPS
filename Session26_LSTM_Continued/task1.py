# task 1 - prepare flipkart price sequence for lstm
import numpy as np

prices = np.array([1200, 1180, 1210, 1195, 1220, 1230, 1215, 1240, 1250, 1245])

# reshape into (samples, timesteps, features)
X = prices[:-1].reshape(1, -1, 1)
y = prices[-1:].reshape(1, 1)

print("X shape:", X.shape)
print("y shape:", y.shape)
