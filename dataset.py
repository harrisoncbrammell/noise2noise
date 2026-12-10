"""PyTorch Dataset: turns .mrd FIDs into Noise2Noise (input, target) pairs.

Pairs two repeats of the same view, skips bad views, divides by the noise sigma,
random freq/phase augmentation, complex -> 2 channels (real, imag).
Full 8192 samples, no crop. Reasoning for each choice: notebooks/01_explore_data.ipynb (Decisions).
"""
import numpy as np
import torch
from load_data import read_mrd, read_params


class FIDDataset(torch.utils.data.Dataset):
    """Noise2Noise pairs: two repeats of the same view, normalized, optionally augmented."""

    def __init__(self, paths, split="train", augment=True):
        self.augment = augment
        self.fids, self.sigmas, self.dts, self.items = [], [], [], []
        for f, path in enumerate(paths):
            data = read_mrd(path)

            #bad record test (step G): FID tail should match the noise window, if not its a glitch (ex view 81) so drop the view
            noise = np.sqrt(np.mean(np.abs(data[0])**2, axis=-1)) #rms of each noise window (repeats, views)
            tail = np.sqrt(np.mean(np.abs(data[1, :, :, 4096:])**2, axis=-1)) #rms of FID after 4096, signal is gone so its just noise
            bad = np.any(tail / noise > 1.5, axis=0) #true if any repeat of a view is >1.5x off

            self.fids.append(data[1]) #keep the FIDs (echo 1) (repeats, views, samples)
            self.sigmas.append(np.sqrt(np.mean(noise**2, axis=0))) #noise level per view from its 4 noise windows, normalizes out the noise drift over the weekend
            self.dts.append(read_params(path)["dt"]) #sample spacing from footer, needed for freq shift

            n = data.shape[2]
            views = range(0, int(0.8 * n)) if split == "train" else range(int(0.8 * n), n) #first 80% train, last 20% test (split by time so neighbor views dont leak)
            self.items += [(f, v) for v in views if not bad[v]] #usable (file, view), one per example

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        f, v = self.items[idx]
        i, j = np.random.choice(4, 2, replace=False) #two different repeats = same signal, independent noise
        x = self.fids[f][i, v] / self.sigmas[f][v] #noise ~1 for every view
        y = self.fids[f][j, v] / self.sigmas[f][v]

        if self.augment: #training only, same shift on both so they stay a valid pair
            t = np.arange(x.shape[-1]) * self.dts[f] #time of each sample (s)
            df, phase = np.random.uniform(-1000, 1000), np.random.uniform(0, 2 * np.pi)
            shift = np.exp(1j * (2 * np.pi * df * t + phase)) #df = field drift, phase = arbitrary receiver phase
            x, y = x * shift, y * shift

        to_tensor = lambda z: torch.from_numpy(np.stack([z.real, z.imag]).astype(np.float32)) #complex -> (2, samples), Conv1d needs real
        return to_tensor(x), to_tensor(y)
