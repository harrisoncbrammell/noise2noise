# Model architecture

A 1D U-Net that denoises complex free-induction decays (FIDs) from a low-field MRI system, trained self-supervised (no clean targets). It is a 1D, complex-valued port of the Noise2Noise U-Net (Lehtinen et al., ICML 2018).

## Data the model sees

| Item | Value |
|---|---|
| Raw record | complex FID, 8192 samples at 33.3 kHz |
| Model input/output | first **2048 samples**, as **2 channels (real, imag)** → tensor `(batch, 2, 2048)` |
| Per acquisition | **4 repeated FIDs** (~1 s apart) + **1 noise-only window** with the same noise statistics |
| Scale | each FID divided by its own noise std **σ** (RMS of the noise window), so input noise ≈ 1. Multiply the output by σ to undo. |

The signal lives in roughly the first 2000 samples; the rest is noise and is set to zero at inference.

## Training modes

All modes share the network and loss; only the (input, target) pair changes.

| Mode | Input | Target | Clean estimate at inference |
|---|---|---|---|
| **Noise2Noise** | repeat *i* | repeat *j ≠ i*, same acquisition | `f(y)` |
| **Noisier2Noise** | `z = y + m` (FID plus a noise window) | `y` | `2·f(z) − z` |
| Noise2Clean (evaluation bound only) | repeat *i* | averaged reference | `f(y)` |

Why it works: with an MSE loss the network learns the expected target given the input. If the target's noise is zero-mean and independent of the input, that expectation is the clean signal.

## Network

U-Net: 5 downsampling levels, skip connections by concatenation, no normalization layers. Every conv is `Conv1d(kernel=5, padding=2)` followed by `LeakyReLU(0.1)`, except the last one, which is linear.

| Stage | Layers | Channels | Length |
|---|---|---|---|
| input | — | 2 | 2048 |
| enc0, enc1 | conv, conv, maxpool(2) → **skip1** | 48 | 1024 |
| enc2 | conv, maxpool → **skip2** | 48 | 512 |
| enc3 | conv, maxpool → **skip3** | 48 | 256 |
| enc4 | conv, maxpool → **skip4** | 48 | 128 |
| enc5 | conv, maxpool | 48 | 64 |
| enc6 (bottleneck) | conv | 48 | 64 |
| dec5 | upsample(2, nearest), concat skip4, conv, conv | 96 | 128 |
| dec4 | upsample, concat skip3, conv, conv | 96 | 256 |
| dec3 | upsample, concat skip2, conv, conv | 96 | 512 |
| dec2 | upsample, concat skip1, conv, conv | 96 | 1024 |
| dec1 | upsample, concat **input**, conv → 64, conv → 32 | 32 | 2048 |
| out | conv (linear, no activation) | 2 | 2048 |

- About **0.55 M parameters**. The receptive field is about 500 samples (~16 ms).
- **Init:** He normal (`std = √2 / √fan_in`) on all convs, except `std = 1 / √fan_in` on the output conv. Biases are zero.

## Training

| Setting | Value |
|---|---|
| Loss | MSE on the normalized signal (the noise is close to white Gaussian) |
| Optimizer | Adam, lr<sub>max</sub> = 1e-3, β1 = 0.9, β2 = 0.99 |
| LR schedule | ramp-up `exp(-5(1-e/10)²)` over the first 10 epochs; ramp-down `exp(-((e-E+30)/2)²/30)` over the last 30, while β1 eases to 0.5 |
| Batch | 64 |
| Augmentation (applied identically to input and target) | random global phase `e^{iφ}`; random frequency shift `e^{i2πΔf·t}`, with Δf ∈ ±1 kHz to cover B0 drift |
| Split | by file (whole acquisitions): train / validation / test |

## Evaluation

- **Reference:** the average of 4 repeats × 11 neighbouring acquisitions (~44 FIDs). Drift over that window is below the 4 Hz frequency resolution.
- **Metrics:** SNR and NRMSE against the reference; peak frequency and linewidth (T2*) preserved.
- **Baselines:** averaging 2 and 4 repeats, Hankel low-rank (Cadzow), MP-PCA.

## Differences from the original Noise2Noise U-Net

| Original (2D images) | Here (1D FIDs) |
|---|---|
| 3×3 convs on 1-channel 256×256 images | kernel-5 1D convs on 2-channel (real/imag) length 2048 |
| Fixed `x/255 − 0.5` scaling | per-FID noise-σ normalization |
| Random translation | random phase and frequency shift |
| k-space data-consistency step (`fspec`) | dropped (no undersampling) |
| Synthetic corruption pairs | real repeated acquisitions and recorded noise |
