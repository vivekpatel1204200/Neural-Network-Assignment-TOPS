# task 5 - when to prefer gru (ai generated ideas)

Asked ChatGPT, it suggested GRU is often preferred:
1. When working with smaller datasets, since GRU has fewer parameters
   and is less likely to overfit.
2. When training speed/compute resources are limited (mobile apps,
   real-time predictions), since GRU trains and runs faster than LSTM.
3. When the sequences aren't extremely long, so the simpler gating in
   GRU is enough to capture the needed patterns without LSTM's extra
   complexity.
