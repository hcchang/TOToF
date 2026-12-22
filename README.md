# TOToF: 3D Imaging of Transparent Objects from Raw ToF Data

Code for **A Dataset and Multi-scale Attention Network for 3D Imaging of Transparent Objects**
Chun-Cheng Yang, Ajmal Saeed Mian, Hung-Chih Chang

[[Paper (PDF)]](paper/TOToF.pdf)

The network predicts the depth of transparent objects using only a Time-of-Flight (ToF) sensor.
Its input is the phase and infrared (IR) images at two modulation frequencies (25 MHz and 50 MHz); no RGB image is needed.

![Network overview](figures/overview.png)

Qualitative results from the paper:

![Qualitative results](figures/qualitative.png)

## Status of this release

This is a **development snapshot from October 2021**, not the exact code behind the numbers in the paper. Known differences:

- The surface-normal (cosine) loss described in the paper is not included. This version trains with a masked, multi-scale MSE depth loss.
- The network applies a spatial attention mask that the paper does not describe.
- Training settings in `options/train.yml` may differ from those in the paper.
- **The dataset and pretrained weights are not included.** We are still trying to locate them and intend to share them here if they are found. What we recover may be incomplete, so we cannot promise a release.

## Installation

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version first. Run all commands from the repository root.

## Data layout

```
datasets/TOToF/
├── Train/
│   └── <category>/
│       ├── data/
│       │   ├── 25M/{confidence,phase}/*.csv
│       │   └── 50M/{confidence,phase}/*.csv
│       ├── gt/100M/phase/*.csv
│       └── mask/*.png
└── Val/
    └── <category>/...
```

- Every CSV holds a 480 x 640 array. `confidence` is the IR image. `phase` and ground truth values are clipped to 1.5.
- `mask` is a 480 x 640 grayscale PNG marking the transparent object region.
- File names must contain a number. Files are sorted by it and matched by order, so every folder of a category needs the same number of files.
- Set the categories to use in `options/*.yml`.

## Training

```bash
python train.py -opt options/train.yml
```

Checkpoints, logs and validation images are written to `experiments/TOToF/`. An interrupted run resumes automatically.

## Testing

Set `pretrain_network_g` in `options/test.yml` to your checkpoint, then:

```bash
python test.py -opt options/test.yml
```

Results are written to `results/`. Metrics (RMSE, REL, MAE, PSNR, SSIM) are computed on the raw depth values over the full image.
The saved 8-bit PNGs are for viewing only: depth above 1.0 is saturated.

## Fixes made for this release

Compared with the 2021 snapshot, unused HINet/BasicSR code was removed and three evaluation bugs were fixed:

- REL returned the same value as MAE; it is now divided by the ground truth depth.
- Predictions and ground truth were clamped to [0, 1] before metrics were computed; they no longer are.
- `test.py` failed on startup.

## Main files

| File | Content |
|---|---|
| `basicsr/models/archs/Transparent3D_arch.py` | Network: attention and depth fusion |
| `basicsr/models/archs/backbone/` | ResNet and MobileNetV2 encoders with 4-channel input |
| `basicsr/models/image_restoration_model.py` | Training, losses and validation |
| `basicsr/data/transparant_image_dataset.py` | Training data loader |
| `basicsr/data/transparent_val_dataset.py` | Validation and test data loader |

## Citation

```bibtex
@misc{yang_totof,
  title  = {A Dataset and Multi-scale Attention Network for 3D Imaging of Transparent Objects},
  author = {Yang, Chun-Cheng and Mian, Ajmal Saeed and Chang, Hung-Chih}
}
```

## License and acknowledgements

Released under the MIT license. This code is based on [HINet](https://github.com/megvii-model/HINet) (MIT) and
[BasicSR](https://github.com/xinntao/BasicSR) (Apache 2.0). See [LICENSE](LICENSE) for both notices. The MIT license covers the code only; the paper in `paper/` remains the copyright of its authors.
