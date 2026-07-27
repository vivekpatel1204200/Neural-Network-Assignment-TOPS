# task 5 - sequence prep function (ai generated)

Used ChatGPT, generated code:

import numpy as np

def prepare_sequence_data(data, timesteps):
    X, y = [], []
    for i in range(len(data) - timesteps):
        X.append(data[i:i+timesteps])
        y.append(data[i+timesteps])
    return np.array(X).reshape(-1, timesteps, 1), np.array(y)

spotify_plays = [100, 120, 90, 150, 130, 160, 140]
X, y = prepare_sequence_data(spotify_plays, timesteps=3)
print(X.shape, y.shape)

How it works: it slides a window of size "timesteps" across the data,
each window becomes one training sample (X), and the value right after
that window becomes the target (y) the model should predict.
