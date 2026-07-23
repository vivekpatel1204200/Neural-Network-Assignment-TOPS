# task 4
# why do we need bias?

def neuron_output(x, w, b):
    return x * w + b

x = 0

case1 = neuron_output(x, 0.5, 0)   # bias = 0
case2 = neuron_output(x, 0.5, 5)   # bias = 5

print("without bias:", case1)
print("with bias:", case2)

# when input is 0, weight doesnt matter at all (0 * anything = 0)
# so without bias the neuron is stuck outputting 0
# bias lets the neuron shift its output even when input is 0
# thats why bias is important, it gives the model more flexibility
