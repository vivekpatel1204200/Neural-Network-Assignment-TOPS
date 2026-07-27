# task 3 - word to index + simulate hidden state updates
import numpy as np

sentence = "I love cricket and IPL matches"
words = sentence.split()

word_to_idx = {w: i for i, w in enumerate(words)}
print("word to index:", word_to_idx)

def rnn_step(x, h_prev):
    W, U, b = 0.4, 0.2, 0.1
    return np.tanh(W * x + U * h_prev + b)

h = 0
for w in words:
    idx = word_to_idx[w]
    h = rnn_step(idx, h)
    print(f"word='{w}' idx={idx} -> hidden_state={h:.4f}")
