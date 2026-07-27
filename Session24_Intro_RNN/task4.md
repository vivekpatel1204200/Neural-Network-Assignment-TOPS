# task 4 - vanishing gradient problem in rnns

When an RNN processes a long sequence, gradients get multiplied
together many times during backprop through time. If these values are
small (less than 1), repeated multiplication makes the gradient shrink
towards zero the further back you go, so earlier time steps barely get
updated. This means the network basically "forgets" long-term
dependencies.

Real world example: in speech recognition, if someone says a long
sentence and an important word is at the very start, a basic RNN might
fail to connect it to something said at the end, causing wrong
transcription/prediction.
