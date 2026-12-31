# EJDIR-Net

PyTorch implementation for *Jitter Compensation in Pushbroom Satellite Imagery Using Physics-Based Simulation and Bottleneck Supervision*.

EJDIR-Net takes one panchromatic patch and estimates line-to-line changes in roll and pitch. A geometric correction layer resamples the input, and a residual decoder refines the aligned image. At inference time the network needs only the image.

## Code, weights and data

| Resource | Contents | Download size |
|---|---|---:|
| [Pretrained weights on Hugging Face](https://huggingface.co/p66134161/EJDIR-Net-Models) | Six PyTorch checkpoints | 473.8 MB |
| [ray_trac on Hugging Face](https://huggingface.co/datasets/p66134161/EJDIR-Net-Dataset) | 95,400 paired patches, line-wise labels and the geographic split | 27.54 GB |

The code, weights and dataset are public. You can clone this repository and download the files without signing in.

## Set up the environment

Clone the repository and create a virtual environment with Python 3.10 or newer.

```sh
git clone https://github.com/P66134161/EJDIR-Net.git
cd EJDIR-Net
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. For GPU training, install the PyTorch build for your CUDA environment first. Run the remaining commands from the repository root with the environment active.

```sh
python -m pip install -r requirements.txt
```

## Restore one patch

For your own image, supply a 512 × 512 single-channel, 8-bit TIFF. This command downloads the EJDIR-Net checkpoint automatically. No training data or telemetry is required.

```sh
python inference.py --input patch.tif --model ejdir_net --repo-id p66134161/EJDIR-Net-Models
```

To try a dataset example, download and extract one archive, then restore a single patch.

```sh
hf download p66134161/EJDIR-Net-Dataset jitter_1.3m.zip --repo-type dataset --local-dir ../ejdir-archives
python -m zipfile -e ../ejdir-archives/jitter_1.3m.zip dataset
python inference.py --input dataset/ray_trac/jitter_1.3m/PAN_250_0_jitter.tif --model ejdir_net --repo-id p66134161/EJDIR-Net-Models
```

The example produces two files under `runs/inference/`.

- `PAN_250_0_jitter_ejdir_net.tif` is the restored patch, clipped and rounded to 8 bits.
- `PAN_250_0_jitter_ejdir_net_increments.npy` is a 512 × 2 array of roll and pitch increments in radians, one pair per scan line.

CUDA is selected when available. Use `--device cpu` for CPU inference or `--output PATH` to change the output directory.

### DeepVibes + JARNet

Use `--model jarnet` for the paired Formosat-8 restoration method. The command loads both `deepvibes.pth` (epoch 16) and `jarnet.pth` (epoch 9) and writes a single restored TIFF.

```sh
python inference.py --model jarnet --repo-id p66134161/EJDIR-Net-Models --input patch.tif
```

DeepVibes estimates roll and pitch increments from the full image. For each axis we subtract the mean over lines 2–512, integrate the increments and center the trajectory. JARNet uses this motion prior to restore the image. The standalone DeepVibes row reports the angular errors.

On first use, `jarnet` and `all` download the [authors’ network definition](https://github.com/naturezhanghn/EJM/blob/84a4f51663ee24499b565298f96488bfc9086cf3/basicsr/models/archs/nafcoafftflownet_arch.py) from GitHub. The loader checks the pinned SHA-256 digest before importing the module. To prepare for offline use, run the JARNet command once while online and retain the PyTorch Hub cache along with both checkpoints.

### Download weights for offline use

Download all six checkpoints once, then supply the directory to `--weights`. Replace `patch.tif` with your input file.

```sh
hf download p66134161/EJDIR-Net-Models --include "*.pth" --local-dir checkpoints
python inference.py --model all --input patch.tif --weights checkpoints
```

The loader looks for local weights first. When it downloads a missing file through `--repo-id` or `EJDIR_MODEL_REPO`, it verifies the [SHA-256 digest](configs/weights.json). DeepVibes predicts increments only. ResUNet-a produces a restored image only.

## Prepare the full dataset

Training and split evaluation require all 16 archives. Allow about 56 GB for the archives and extracted data together. The following commands use the same archive directory as the single-patch example.

```sh
hf download p66134161/EJDIR-Net-Dataset --repo-type dataset --include "*.zip" --local-dir ../ejdir-archives
```

Run the following in a Python session from the repository root.

```python
from pathlib import Path
from zipfile import ZipFile

archives = Path("../ejdir-archives")
names = ["stable"] + [f"jitter_{i / 10:.1f}m" for i in range(1, 16)]
for name in names:
    with ZipFile(archives / f"{name}.zip") as archive:
        archive.extractall("dataset")
```

The loader expects `dataset/ray_trac/stable/` and `dataset/ray_trac/jitter_0.1m/` through `jitter_1.5m/`. If you extract elsewhere, pass the directory containing these 16 folders to `--data`. The bundled [split table](dataset/split.csv) assigns 68,760 pairs to training, 7,560 to validation and 19,080 to testing. See the [dataset guide](dataset/README.md) for file formats and units.

## Train

Train EJDIR-Net from scratch on the full dataset. The [default configuration](configs/ejdir_net.yaml) uses a batch size of four and accumulates gradients over two batches per update.

```sh
python train.py --config configs/ejdir_net.yaml --data dataset/ray_trac --output runs
```

The run creates `runs/ejdir_net/ejdir_net.csv` and `runs/ejdir_net/ejdir_net.pth`. Use a fresh `--output` parent if the model directory already exists. To restore a patch with your own checkpoint, run

```sh
python inference.py --input patch.tif --model ejdir_net --weights runs/ejdir_net --output runs/restored
```

To train a comparison model, substitute `configs/ijc_net.yaml`, `configs/restore_gan.yaml`, `configs/resunet_a.yaml` or `configs/deepvibes.yaml` for the EJDIR-Net configuration.

EJDIR-Net trains the encoder and jitter estimator first, then the residual decoder, then the full network. Each stage starts from the preceding selected weights. The encoder uses the lowest validation loss. During decoder and joint training, a checkpoint replaces the current best when PSNR and SSIM both hold or improve and at least one improves.

[Training histories](history/) combine the original epoch records into one CSV per model. Epoch numbers restart at each stage. The critic loss applies to RestoreGAN. PSNR and SSIM in these logs are validation metrics for EJDIR-Net checkpoint selection. The displacement penalty contributes only to the training objective.

### Train the JARNet restorer

```sh
python train.py --config configs/jarnet.yaml --data dataset/ray_trac --repo-id p66134161/EJDIR-Net-Models
python inference.py --model jarnet --weights runs/jarnet --repo-id p66134161/EJDIR-Net-Models --input patch.tif
```

Training freezes DeepVibes and estimates motion before sampling aligned 128 × 128 crops. The loss uses image, flow, VGG19 feature and Fourier terms. Torchvision downloads the VGG19 weights for training. Validation uses full patches and selects the lowest image MAE. The [epoch log](history/jarnet.csv) reports the step-weighted mean of the recorded training losses and the learning rate at the end of each epoch.

For local training, replace `--repo-id` and its value with `--weights checkpoints` pointing to the directory containing `deepvibes.pth`. For offline inference with your trained restorer, put that same prior beside `runs/jarnet/jarnet.pth`.

## Compare models

After extracting all 16 archives and downloading the six checkpoints, run

```sh
python inference.py --model all --split test --data dataset/ray_trac --weights checkpoints
```

This writes `runs/inference/comparison.csv`. For a single method, replace `all` with its configuration name, such as `ejdir_net`.

The [recorded comparison](outputs/comparison.csv) covers 19,080 held-out patches. All methods use the same geographic split. The input row uses zero angular increments and the degraded image. A dash indicates an output the method does not produce.

| Model | Roll MAE (µrad) ↓ | Pitch MAE (µrad) ↓ | Image MAE ↓ | PSNR (dB) ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Input | 0.0525 | 0.0525 | 0.0270 | 28.41 | 0.7938 |
| ResUNet-a | — | — | 0.0257 | 28.90 | 0.8132 |
| IJC-Net | 0.0209 | 0.0238 | 0.0233 | 29.59 | 0.8450 |
| RestoreGAN | 0.0377 | 0.0439 | 0.0259 | 28.58 | 0.8125 |
| DeepVibes | 0.0244 | 0.0249 | — | — | — |
| DeepVibes + JARNet | — | — | 0.0228 | 29.68 | 0.8523 |
| **EJDIR-Net** | **0.0108** | **0.0111** | **0.0149** | **33.75** | **0.9321** |

Metrics are averaged per patch. Image scores use floating-point predictions before clipping, with a reference range of 1. Angular errors measure increments between consecutive lines. Device, precision and batch size can affect the last digits.

## Related implementations

The comparison models are project adaptations for this single-channel benchmark. Please cite the corresponding work when using them.

- **IJC-Net** · Zhang, Iwasaki and Xu (2019). [Attitude Jitter Compensation for Remote Sensing Images Using Convolutional Neural Network](https://doi.org/10.1109/LGRS.2019.2897710).
- **RestoreGAN** · Wang et al. (2021). Jitter Detection and Image Restoration Based on Generative Adversarial Networks in Satellite Images. *Sensors*, 21, 4693.
- **ResUNet-a** · Diakogiannis et al. (2020). ResUNet-a: A Deep Learning Framework for Semantic Segmentation of Remotely Sensed Data. *ISPRS Journal of Photogrammetry and Remote Sensing*, 162, 94–114.
- **DeepVibes** · Nguyen, de Vieilleville and Weiss (2024). DeepVibes: Correcting Microvibrations in Satellite Imaging With Pushbroom Cameras. *IEEE TGRS*, 62.
- **JARNet** · Zhang et al. (2025). [Jitter-Aware Restoration With Equivalent Jitter Model for Remote Sensing Push-Broom Image](https://doi.org/10.1109/TGRS.2025.3529671). [Author repository](https://github.com/naturezhanghn/EJM).

## License

Project-owned code and documentation use [MITNC-1.0](LICENSE). Section 2 excludes Anthropic and the other parties it defines. Third-party materials retain their own terms. Model weights and image data are distributed separately and require their own terms.
