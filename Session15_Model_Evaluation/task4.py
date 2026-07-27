# task 4 - accuracy, precision, recall
from sklearn.metrics import accuracy_score, precision_score, recall_score
import numpy as np

# assuming y_test and predictions already exist
# y_pred = model.predict(x_test)
# y_pred_classes = np.argmax(y_pred, axis=1)

y_test = np.array([0, 1, 2, 1, 0])
y_pred_classes = np.array([0, 1, 1, 1, 0])  # dummy example

acc = accuracy_score(y_test, y_pred_classes)
prec = precision_score(y_test, y_pred_classes, average='macro')
rec = recall_score(y_test, y_pred_classes, average='macro')

print("accuracy:", acc)
print("precision:", prec)
print("recall:", rec)
