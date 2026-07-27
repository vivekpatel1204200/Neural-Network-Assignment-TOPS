# task 2 - gru vs lstm comparison

| Aspect | LSTM | GRU |
|---|---|---|
| Number of gates | 3 (forget, input, output) | 2 (update, reset) |
| Cell state | Separate cell state + hidden state | Only hidden state, no separate cell state |
| Parameters | More parameters (slower to train) | Fewer parameters (faster to train) |

Overall, GRU simplifies LSTM by merging the cell state into the hidden
state and reducing the gates, making it lighter and quicker while
still handling long term dependencies reasonably well.
