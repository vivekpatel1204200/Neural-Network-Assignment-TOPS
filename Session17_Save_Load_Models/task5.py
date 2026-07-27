# task 5 - save architecture + weights separately (ai generated + tested)
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(10,)),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy')

# save architecture as json
json_config = model.to_json()
with open('model_architecture.json', 'w') as f:
    f.write(json_config)

# save weights separately
model.save_weights('model_weights.weights.h5')

# load back
with open('model_architecture.json', 'r') as f:
    loaded_json = f.read()
loaded_model = keras.models.model_from_json(loaded_json)
loaded_model.load_weights('model_weights.weights.h5')

sample = np.random.rand(1, 10)
print("original prediction:", model.predict(sample))
print("loaded model prediction:", loaded_model.predict(sample))
# both predictions should match since weights and architecture are identical
