# task 5 - improvement suggestion (used chatgpt)

Asked ChatGPT for one improvement for the CNN, it suggested adding a
second Conv2D + MaxPooling2D block before flattening, so the network
can learn deeper/more complex features instead of just one shallow
conv layer. Implemented this by stacking another Conv2D(64, (3,3))
and MaxPooling2D((2,2)) after the first pooling layer in task2/task3 code.
