# task 3 - visualize gru update/reset gates over sequence
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

ratings = [4, 5, 3, 4, 5, 2, 4]  # spotify song ratings over time
Wz, Uz, Wr, Ur = 0.5, 0.3, 0.4, 0.2

h = 0
update_gates = []
reset_gates = []

for x in ratings:
    z = sigmoid(Wz * x + Uz * h)
    r = sigmoid(Wr * x + Ur * h)
    update_gates.append(z)
    reset_gates.append(r)
    h = z  # rough placeholder update for demo purpose

plt.plot(update_gates, label="update gate")
plt.plot(reset_gates, label="reset gate")
plt.legend()
plt.title("GRU gate activations over time")
plt.savefig("gru_gates.png")
plt.show()
