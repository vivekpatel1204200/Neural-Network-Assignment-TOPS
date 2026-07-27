# task 4 - feature extraction vs full fine-tuning comparison

Tested on a small tshirt dataset (2-3 classes):

Feature extraction (all base layers frozen):
- Trained faster, validation accuracy plateaued lower, less prone to
  overfitting since fewer trainable params.

Full fine-tuning (some layers trainable):
- Took longer per epoch, validation accuracy went a bit higher, but
  started overfitting sooner (train accuracy way higher than val
  accuracy after a few epochs) since the dataset was small.

Summary: for this small dataset, feature extraction generalized better
overall because full fine-tuning overfit quickly with so few images.
With a bigger dataset, fine-tuning would probably win instead.
