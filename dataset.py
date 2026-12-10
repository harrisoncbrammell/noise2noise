"""PyTorch Dataset that turns loaded FIDs into training pairs.

Job: everything about how our data becomes (input, target) tensors:
  pairing, cropping to 2048 samples, dividing by the noise sigma,
  complex -> 2 channels (real, imag), random phase/frequency augmentation.
Used by: train.py, check.py
Imports from this project: load_data
"""
