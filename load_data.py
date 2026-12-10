"""Read MR Solutions .mrd files into numpy arrays.

Job: file format only. Turn a .mrd file into a complex numpy array.
Used by: dataset.py, check.py
Imports from this project: nothing

File layout (from inspecting the data):
  512-byte header, then complex int16 samples, then a short text footer.
  Data order: [echo 2][repeat 4][minute 2880][sample 8192]
    echo 0 = noise-only window, echo 1 = FID
"""
