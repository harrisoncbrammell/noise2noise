# noise2noise (low-field MRI)

Self-supervised denoising and EMI removal for low-field MRI FID and noise data, in PyTorch.

## Setup

Needs [pixi](https://pixi.sh) and an NVIDIA driver with CUDA 12+ (Windows or Linux).

```
pixi run gpu-check
```

Raw data (`.mrd`) is not in this repo. It lives in a shared folder outside it (on the dev machine `D:\Data\low_field_noise`), with a `README.md` there describing each dataset, its channels and the file format.

## References

- J. Lehtinen, J. Munkberg, J. Hasselgren, S. Laine, T. Karras, M. Aittala, T. Aila.
  *Noise2Noise: Learning Image Restoration without Clean Data.* ICML 2018.
  [arXiv:1803.04189](https://arxiv.org/abs/1803.04189).
  Original TensorFlow code: [NVlabs/noise2noise](https://github.com/NVlabs/noise2noise) (CC BY-NC 4.0; not included or used here).
- N. Moran, D. Schmidt, Y. Zhong, P. Coady.
  *Noisier2Noise: Learning to Denoise from Unpaired Noisy Data.* 2019.
  [arXiv:1910.11908](https://arxiv.org/abs/1910.11908).
