# task 5 - pooling layer benefits, real world example

On Instagram, after a conv layer detects edges and textures in a photo,
the feature maps can get pretty large. A pooling layer shrinks these
feature maps down (like taking the max value in each small region),
so the network has way fewer numbers to process in the next layers.
This makes the app faster and cheaper to run, while still keeping the
important features (like "this looks like a face" or "this looks like
a pizza") that Zomato or Instagram need to recognize things correctly.
