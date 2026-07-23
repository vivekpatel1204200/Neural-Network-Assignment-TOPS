import numpy as np

# Q1 - MSE
def calculate_mse(predictions, targets):
    predictions = np.array(predictions)
    targets = np.array(targets)
    return np.mean((predictions - targets) ** 2)

preds = [3, 5, 2, 8]
targs = [2, 5, 3, 7]
print("MSE:", calculate_mse(preds, targs))


# Q2 - MAE
actual_ratings = [4, 3, 5, 2, 1]
predicted_ratings = [5, 2, 4, 2, 1]

mae = np.mean(np.abs(np.array(actual_ratings) - np.array(predicted_ratings)))
print("MAE:", mae)


# Q3 - binary cross entropy
def binary_cross_entropy(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

y_true = [1, 0, 1]
y_pred = [0.9, 0.2, 0.7]
print("Binary Cross Entropy:", binary_cross_entropy(y_true, y_pred))


# Q4 - categorical cross entropy
y_true_cat = np.array([0, 0, 1])
y_pred_cat = np.array([0.2, 0.3, 0.5])

cce = -np.sum(y_true_cat * np.log(y_pred_cat))
print("Categorical Cross Entropy:", cce)


# Q5 - real world example
# App: Zomato food delivery time prediction
# Predicting delivery time (a number, e.g. 25 mins) is a regression problem,
# so MSE fits best since it penalizes big time errors more than small ones,
# which matters because customers get more upset over longer delays.
