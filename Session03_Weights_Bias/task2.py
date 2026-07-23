# task 2
# instagram likes example

def neuron_output(input_value, weight, bias):
    return input_value * weight + bias

likes = [100, 250, 40, 500, 12]  # likes on 5 posts
w = 0.8
b = 2

for l in likes:
    out = neuron_output(l, w, b)
    print("likes =", l, "-> output =", out)
