# task 3 - lstm cell architecture diagram

Draw a box labeled "LSTM Cell" with these parts inside, arrows flowing
left to right:

- Cell State (C_t): the "memory line" that runs through the whole cell,
  carries long term info
- Forget Gate: decides what part of old cell state to throw away
- Input Gate: decides what new information to add to cell state
- Output Gate: decides what part of cell state becomes the hidden
  state / output at this step

Label inputs coming in: x_t (current input), h_(t-1) (previous hidden
state), C_(t-1) (previous cell state). Label outputs going out: h_t, C_t
