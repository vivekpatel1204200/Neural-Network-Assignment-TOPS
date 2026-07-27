# task 5 - unrolling lstm through time

Unrolling an LSTM through time means drawing/treating the same LSTM
cell as if it's repeated once for every time step in the sequence,
with the hidden state and cell state passed from one copy to the next.
For a playlist app predicting the next song, if a user played songs
A, B, C, D in order, the LSTM gets "unrolled" 4 times - one cell for
each song - and each copy passes its memory forward, so by the time it
reaches song D it has context from A, B, and C to help predict what
song E might be next.
