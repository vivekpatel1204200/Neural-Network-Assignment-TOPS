# task 4 - gru vs lstm comparison table

| Metric | GRU | LSTM |
|---|---|---|
| Training time | Usually faster | Usually slightly slower |
| Final accuracy/loss | Comparable, close to lstm | Comparable, close to gru |
| Parameters | Fewer (2 gates) | More (3 gates + cell state) |

GRU performed slightly faster here because it has fewer gates to
compute in each step, while accuracy stayed roughly similar to LSTM
for this small dataset.
