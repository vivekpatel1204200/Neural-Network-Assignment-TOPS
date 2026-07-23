# task 4
# hard sigmoid

def hard_sigmoid(x):
    return max(0, min(1, 0.2 * x + 0.5))

test_inputs = [-3, -1, 0, 1, 3]

for x in test_inputs:
    print("x =", x, "-> hard_sigmoid =", hard_sigmoid(x))
