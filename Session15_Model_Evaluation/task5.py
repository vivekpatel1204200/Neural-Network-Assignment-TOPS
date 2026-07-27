# task 5 - roc curve and auc
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize
import numpy as np

# dummy example, in real case use actual model.predict probabilities
y_test = np.array([0, 1, 2, 1, 0])
y_pred_probs = np.array([
    [0.7, 0.2, 0.1],
    [0.1, 0.8, 0.1],
    [0.2, 0.3, 0.5],
    [0.1, 0.7, 0.2],
    [0.6, 0.3, 0.1],
])

auc = roc_auc_score(y_test, y_pred_probs, multi_class='ovr')
print("auc score:", auc)
