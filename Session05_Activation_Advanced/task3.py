# task 3
# softmax for multi class

import numpy as np

def softmax(scores):
    exp_scores = np.exp(scores)
    return exp_scores / np.sum(exp_scores)

scores = [2.0, 1.0, 0.1, 0.5]
probs = softmax(scores)

print([round(p, 3) for p in probs])
