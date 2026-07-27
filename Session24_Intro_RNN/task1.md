# task 1 - why rnn over feedforward network

step_counts = [8000, 7500, 9000, 6000, 10000, 8500, 7000]

A regular feedforward network treats each day as an independent input,
it has no memory of what happened the day before. But steps taken today
depend on the pattern from previous days (like weekday vs weekend
routine). RNNs keep a hidden state that carries information from
previous time steps forward, so they can pick up on trends/patterns
in the sequence, which a feedforward net just can't do.
