"""Read MR Solutions .mrd files into numpy arrays.

File layout (from inspecting the data):
  512-byte header, then complex int16 samples, then a short text footer.
  Data order: [echo 2][repeat 4][minute 2880][sample 8192]
    echo 0 = noise-only window, echo 1 = FID
"""
import numpy
import struct

def read_mrd(path):
    with open(path, "rb") as f: #rb=read binary
        header = f.read(512) #first 512 bytes are header

    samples, views, views2, slices = struct.unpack_from("<4i", header, 0) #<=little endian 4i is 4, 4byte ints, so gives the first 16 bytes
    echoes = struct.unpack_from("<i", header, 152)[0] #decode byte 152 as a single int
    n_values = samples * views * slices * echoes * 2 # total number of int16 values stored (2 is for real and img components)

    raw = numpy.memmap(path, dtype="<i2", mode="r", offset=512, shape=(n_values,)) #read into disk as 1d array of all the values
    raw = raw.reshape(echoes, slices, views, samples, 2) #reshape to 5d array without having to copy anything

    data = raw[..., 0].astype(numpy.float32) + 1j * raw[..., 1].astype(numpy.float32)

    return data.astype(numpy.complex64) #complex64 array (echos, slices, views, samples)


def read_params(path):
    """Read the text footer at the end of the file -> dict of settings.
    Adds numbers: params["dt"] (seconds between samples), params["t_int"] (seconds between views)."""
    with open(path, "rb") as f:
        f.seek(-2000, 2)                         # footer is in the last ~1000 bytes of the file
        text = f.read().decode("latin-1")        # bytes -> text
    params = {}
    for line in text[text.find(":PPL"):].splitlines():   # footer starts at ":PPL", one ":KEY value" per line
        key, _, value = line.lstrip(":").partition(" ")
        if key == "VAR":                         # ":VAR t_int, 60" -> key "t_int", value "60"
            key, _, value = value.partition(",")
        params[key.strip()] = value.strip()
    params["dt"] = float(params["SAMPLE_PERIOD"].split("KHz")[1].split()[0]) * 1e-6   # "...33.3 KHz  30 µs" -> 30e-6
    if "t_int" in params:
        params["t_int"] = float(params["t_int"])
    return params