# task 1
# simple neuron function

def neuron_output(input_value, weight, bias):
    output = input_value * weight + bias
    return output

# testing it
print(neuron_output(5, 0.5, 1))
print(neuron_output(10, 0.2, -1))
print(neuron_output(0, 1, 2))
