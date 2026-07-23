# task 5
# no numpy allowed here, plain python only

def neuron_output(inputs, weights, bias):
    total = 0
    for i in range(len(inputs)):
        total += inputs[i] * weights[i]
    total += bias
    return total

# spotify playlist example
inputs = [2, 4, 1]
weights = [0.6, 0.3, 0.1]
bias = 1

result = neuron_output(inputs, weights, bias)
print("result:", result)
