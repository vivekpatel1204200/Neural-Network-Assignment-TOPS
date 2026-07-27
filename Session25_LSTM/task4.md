# task 4 - lstm gates walkthrough, zomato orders

sequence: ['pizza', 'burger', 'pasta', 'pizza']

Step 1 (pizza):
- forget gate = 0 (nothing to forget yet, cell state is empty)
- input gate = 1 (store "pizza" info into cell state)
- output gate = 1 (output hidden state reflecting "pizza")

Step 2 (burger):
- forget gate = 0 (keep pizza info, it might still matter)
- input gate = 1 (add "burger" info to cell state too)
- output gate = 1 (hidden state now reflects both pizza+burger pattern)

By step 4 (pizza again), the cell state has built up a pattern that
"pizza" keeps repeating, so the model can predict it might come up again.
