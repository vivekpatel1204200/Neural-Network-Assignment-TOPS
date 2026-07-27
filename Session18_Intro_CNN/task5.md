# task 5 - translation invariance real world example

Instagram's face filter can detect your face whether you're standing in
the center, left corner, or top of the frame. This works because CNNs
use the same filter across the whole image (weight sharing), so a face
pattern gets recognized no matter where it appears in the photo.
Similarly Zomato's food recognition can spot a "pizza" whether it's
placed in the middle or edge of the uploaded photo, without needing
separate training for every possible position.
