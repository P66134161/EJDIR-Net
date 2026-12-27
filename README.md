# EJDIR-Net

PyTorch implementation for *Jitter Compensation in Pushbroom Satellite Imagery Using Physics-Based Simulation and Bottleneck Supervision*.

EJDIR-Net takes one panchromatic patch and estimates line-to-line changes in roll and pitch. A geometric correction layer resamples the input, and a residual decoder refines the aligned image. At inference time the network needs only the image.

## Restore a patch

Use Python 3.10 or newer. Install a PyTorch build for your hardware, then install the remaining packages from the repository root.

```sh
python -m pip install -r requirements.txt
```

Place `ejdir_net.pth` in `checkpoints/` or point `--weights` to the directory containing the checkpoint. Supply a single 512 × 512 grayscale TIFF with 8-bit samples.

```sh
python inference.py --input patch.tif --model ejdir_net
```

This writes `runs/inference/patch_ejdir_net.tif` and `patch_ejdir_net_increments.npy`. The array has 512 rows, one per scan line, with roll and pitch increments in radians. The saved image is clipped and rounded to 8 bits. CUDA is selected when available. Use `--device cpu` to run on the CPU.

For weights hosted on Hugging Face, supply `--repo-id OWNER/MODEL_REPO` or set `EJDIR_MODEL_REPO`. The loader tries local files first and checks downloads against [the checkpoint digests](configs/weights.json).

## Compare models

Follow the [dataset instructions](dataset/README.md) to extract the paired data. The default root is `dataset/ray_trac`. To use another location, pass `--data` with the path to `ray_trac`.

```sh
python inference.py --model all --split test --weights checkpoints
```

The command writes one `runs/inference/comparison.csv`. Use `--model all --input patch.tif` for individual predictions.

The [recorded comparison](outputs/comparison.csv) covers 19,080 held-out patches. All methods use the same geographic split. The input row uses zero angular increments and the degraded image. A dash indicates an output the method does not produce.

| Model | Roll MAE (µrad) ↓ | Pitch MAE (µrad) ↓ | Image MAE ↓ | PSNR (dB) ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Input | 0.0525 | 0.0525 | 0.0270 | 28.41 | 0.7938 |
| ResUNet-a | — | — | 0.0257 | 28.90 | 0.8132 |
| IJC-Net | 0.0209 | 0.0238 | 0.0233 | 29.59 | 0.8450 |
| RestoreGAN | 0.0377 | 0.0439 | 0.0259 | 28.58 | 0.8125 |
| DeepVibes | 0.0244 | 0.0249 | — | — | — |
| **EJDIR-Net** | **0.0108** | **0.0111** | **0.0149** | **33.75** | **0.9321** |

Metrics are averaged per patch. Image scores use floating-point predictions before clipping, with a reference range of 1. Angular errors measure increments between consecutive lines. Device, precision and batch size can affect the last digits.

## Train

```sh
python train.py --config configs/ejdir_net.yaml
```

Choose a [configuration](configs/) by model name. The other configurations are `ijc_net`, `restore_gan`, `resunet_a` and `deepvibes`. Each run writes one epoch log and one selected checkpoint under `runs/<model>/`. Use a fresh `--output` directory for each new run. To use the trained model, pass its directory to `inference.py --weights`.

EJDIR-Net trains the encoder and jitter estimator first, then the residual decoder, then the full network. Each stage starts from the preceding selected weights. The encoder uses the lowest validation loss. During decoder and joint training, a checkpoint replaces the current best when PSNR and SSIM both hold or improve and at least one improves.

[Training histories](history/) combine the original epoch records into one CSV per model. Epoch numbers restart at each stage. The critic loss applies to RestoreGAN. PSNR and SSIM in these logs are validation metrics for EJDIR-Net checkpoint selection. The displacement penalty contributes only to the training objective.

## Related implementations

The comparison models are project adaptations for this single-channel benchmark. Please cite the corresponding work when using them.

- **IJC-Net** · Zhang, Iwasaki and Xu (2019). [Attitude Jitter Compensation for Remote Sensing Images Using Convolutional Neural Network](https://doi.org/10.1109/LGRS.2019.2897710).
- **RestoreGAN** · Wang et al. (2021). Jitter Detection and Image Restoration Based on Generative Adversarial Networks in Satellite Images. *Sensors*, 21, 4693.
- **ResUNet-a** · Diakogiannis et al. (2020). ResUNet-a: A Deep Learning Framework for Semantic Segmentation of Remotely Sensed Data. *ISPRS Journal of Photogrammetry and Remote Sensing*, 162, 94–114.
- **DeepVibes** · Nguyen, de Vieilleville and Weiss (2024). DeepVibes: Correcting Microvibrations in Satellite Imaging With Pushbroom Cameras. *IEEE TGRS*, 62.

## License

Project-owned code and documentation use [MITNC-1.0](LICENSE). Section 2 excludes Anthropic and the other parties it defines. Third-party materials retain their own terms. Model weights and image data are distributed separately and require their own terms.
