# Depth in Eyes

**Anatomy-Aware Depth Cues for Boosting Retinal Image Analysis Tasks**

This repository provides a monocular depth-estimation pipeline for retinal
fundus images. It supports multi-view inference, polar transformation, depth
visualization, and optional confidence/smoothness-based quality assessment.

> **Research use only.** This project is not a medical device and must not be
> used as the sole basis for diagnosis or clinical decisions.

## Features

- Depth prediction zero-shot model: (Depth Anything： where the
  corresponding checkpoint is available).
- Batch inference on images in a directory.
- Augmentations and ensemble aggregation (`mean` or `median`).
- Optional polar transformation for circular fundus structures.
- Optional background masking.
- Per-image depth maps and quality scores.
- Optional confidence, smoothness, and combined quality-map visualizations.
- A demo for interactive single-image prediction.

## Repository layout

```text
.
├── run.py                    # Batch depth estimation and quality assessment
├── run_depth_estimation.sh   # Configurable shell wrapper
├── app.py                    # Gradio interactive demo
├── requirements.txt          # Main Python dependencies
├── checkpoints/              # Depth Anything V2 checkpoints
├── Depth_LM/                 # Model implementation used by run.py
├── metric_depth/             # Metric-depth utilities
└── assets/examples/          # Demo example images
```

## Requirements

- Python 3.8 or newer
- PyTorch and torchvision
- A CUDA-capable GPU is recommended for practical batch processing.
- CPU and Apple MPS inference may work through PyTorch, but will be slower.
- Sufficient disk space for generated depth maps and visualizations.

Install the dependencies from the repository root:

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a CUDA installation, install a PyTorch build matching the CUDA version on
your system before installing the remaining dependencies. See the
[official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Model checkpoints

The batch pipeline loads checkpoints from `checkpoints/` using the following
naming convention:

```text
checkpoints/depth_anything_v2_<encoder>.pth
```

For example, the `vitb` model is loaded from:

```text
checkpoints/depth_anything_v2_vitb.pth
```

The repository currently contains `vits`, `vitb`, and `vitl` checkpoints.
Select an encoder whose checkpoint is present before starting inference.

The model implementation is based on
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
Please follow the model repository's license and usage requirements.

## Quick start

### Batch inference with the Python script

Run from the repository root:

```bash
python run.py \
    --encoder vitb \
    --img-path /path/to/fundus_images \
    --outdir /path/to/results \
    --input-size 256 \
    --seed 14 \
    --num-augmentations 3 \
    --ensemble-method mean \
    --use-polar \
    --compute-quality \
    --save-sub-quality-maps \
    --save-quality-summary
```

Replace `/path/to/fundus_images` and `/path/to/results` with paths on your
system. On Windows, quote paths containing spaces:

```powershell
python run.py `
    --encoder vitb `
    --img-path "D:\data\fundus_images" `
    --outdir "D:\results\fundus_depth"
```

The output directory is created automatically. The script processes supported
image files directly inside `--img-path`; it does not recursively search
subdirectories.

### Use the shell wrapper

`run_depth_estimation.sh` contains dataset paths and processing options in one
place. Edit at least `PYTHON_ENV`, `DATASET`, and the corresponding image/output
paths before running:

```bash
chmod +x run_depth_estimation.sh
bash run_depth_estimation.sh
```

Supported dataset labels in the wrapper include `G1020`, `ORIGA`, `PAPILA`,
`REFUGE`, and `CUSTOM`. The paths in the wrapper are examples for the original
development environment and should be changed for your machine.

### Interactive Gradio demo

The demo loads the `vitl` checkpoint by default:

```bash
python app.py
```

Open the local URL printed by Gradio in a browser. The demo accepts one image
at a time and provides a slider comparison, an 8-bit grayscale depth map, and
a 16-bit raw output. To use another encoder, update `encoder` in `app.py` and
make sure the matching checkpoint exists.

## Input data

Place images in a single directory:

```text
images/
├── image001.jpg
├── image002.png
├── image003.tif
└── ...
```

Supported extensions are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, and `.tiff`
(case-insensitive). Images should be retinal fundus images with reasonable
exposure and focus. The pipeline accepts different input resolutions and
resizes images internally according to `--input-size`.

## Command-line options

The complete parser is defined in `run.py`. The most commonly used options are
listed below.

### General options

| Option | Description | Default |
| --- | --- | --- |
| `--img-path` | Directory containing input images | Project-specific default |
| `--outdir` | Root output directory | Project-specific default |
| `--encoder` | `vits`, `vitb`, `vitl`, or `vitg` | `vitb` |
| `--input-size` | Inference input size | `256` |
| `--seed` | Random seed | `14` |
| `--pred-only` | Keep prediction-only display behavior | Disabled |
| `--grayscale` | Disable color visualization | Disabled |

### Ensemble and geometric options

| Option | Description | Default |
| --- | --- | --- |
| `--num-augmentations` | Number of augmented views | `5` |
| `--ensemble-method` | Combine views with `mean` or `median` | `mean` |
| `--use-polar` | Add a polar-transformed branch | Disabled |
| `--polar-center-method` | `center` or `brightness` | `center` |
| `--mask-background` | Mask dark background regions | Disabled |
| `--bg-threshold` | Background intensity threshold | `10` |

### Quality-assessment options

Quality assessment is disabled unless `--compute-quality` is provided.

| Option | Description | Default |
| --- | --- | --- |
| `--compute-quality` | Compute confidence and smoothness scores | Disabled |
| `--use-edge-aware` | Use edge-aware smoothness | Disabled |
| `--quality-alpha` | Confidence sensitivity | `1.0` |
| `--quality-beta` | Smoothness sensitivity | `15.0` |
| `--edge-threshold` | Edge threshold for edge-aware scoring | `0.1` |
| `--confidence-weight` | Weight of confidence score | `0.6` |
| `--smoothness-weight` | Weight of smoothness score | `0.4` |
| `--save-quality-viz` | Save legacy quality visualizations | Disabled |
| `--save-sub-quality-maps` | Save confidence and smoothness maps | Disabled |
| `--save-quality-summary` | Save `quality_summary.csv` | Disabled |

### Pixel-level quality maps

These options require `--compute-quality`:

```bash
python run.py \
    --img-path /path/to/images \
    --outdir ./results \
    --compute-quality \
    --compute-quality-map \
    --save-quality-map-viz \
    --quality-map-conf-weight 0.9 \
    --quality-map-smooth-weight 0.1
```

## Output files

The script creates a model-specific directory below `--outdir`. Its name
contains the encoder and enabled ensemble/masking settings. Typical outputs
include:

```text
results/
└── Depth_Anything_V2/
    └── vitb_ensemble3_polar_mean/
        ├── image001_gray.png
        ├── image001_color.png
        ├── image001_combined.png
        ├── image001_quality.txt
        ├── image001_confidence_map.png
        ├── image001_smoothness_map.png
        ├── image001_quality_map.png
        └── quality_summary.csv
```

Only files associated with enabled options are written.

### File descriptions

- `*_gray.png`: normalized grayscale depth visualization.
- `*_color.png`: colorized depth visualization.
- `*_combined.png`: combined visualization for quick inspection.
- `*_quality.txt`: per-image confidence, smoothness, and combined scores.
- `*_confidence_map.png` / `*_confidence_map.npy`: confidence map, when
  requested.
- `*_smoothness_map.png` / `*_smoothness_map.npy`: smoothness map, when
  requested.
- `*_quality_map.png` / `*_quality_map.npy`: pixel-level combined quality map,
  when requested.
- `quality_summary.csv`: one-row-per-image summary, when requested.

Depth values are relative predictions from a monocular model. They should not
be interpreted as metric physical distances without additional calibration.

## Interpreting quality scores

The combined score is intended as a research-oriented filtering signal, not a
clinical measurement. A simple project-level interpretation is:

| Combined score | Suggested interpretation |
| --- | --- |
| `>= 0.75` | High quality; usually suitable for downstream research |
| `0.65–0.75` | Good quality; inspect samples for critical experiments |
| `0.55–0.65` | Fair quality; review before use |
| `< 0.55` | Poor quality; flag for manual inspection or exclusion |

Scores can be affected by illumination, blur, artifacts, field of view, and
the selected model/configuration. Always inspect the original image and
visualizations before filtering a dataset.

## Common workflows

### Quick test on a small subset

```bash
python run.py \
    --encoder vits \
    --img-path ./test_images \
    --outdir ./test_results \
    --input-size 256 \
    --num-augmentations 1
```

This is useful for checking paths, checkpoint availability, and dependencies
before processing a large dataset.

### Faster inference

- Use `vits` instead of a larger encoder.
- Reduce `--input-size`.
- Set `--num-augmentations 1`.
- Disable `--use-polar` and quality options when they are not needed.

### More robust research inference

- Use a larger available encoder.
- Increase `--num-augmentations`.
- Keep the random `--seed` fixed for reproducibility.
- Compare `mean` and `median` aggregation on a validation subset.
- Save quality maps for manual inspection.

### Processing several datasets

Run the command once for each dataset, using separate output directories:

```bash
for dataset in REFUGE ORIGA PAPILA G1020; do
    python run.py \
        --encoder vitb \
        --img-path "/data/${dataset}/images" \
        --outdir "/results/${dataset}" \
        --input-size 256 \
        --num-augmentations 3 \
        --use-polar \
        --compute-quality \
        --save-quality-summary
done
```

Keep the input and output directories separate to avoid overwriting results.
For very large datasets, process smaller subsets and retain the generated
configuration, logs, and seed information.

## Troubleshooting

### `No module named ...`

Activate the intended virtual environment and install `requirements.txt`.
For PyTorch installation problems, use the installation command generated by
the [PyTorch selector](https://pytorch.org/get-started/locally/).

### Checkpoint not found

Confirm that the selected encoder has a file with the expected name:

```text
checkpoints/depth_anything_v2_<encoder>.pth
```

Run the command from the repository root, or update the checkpoint path in the
corresponding Python file if the project is deployed elsewhere.

### No images are processed

Check that:

1. `--img-path` is the directory containing the images, not its parent.
2. Files use one of the supported extensions.
3. Images are directly in that directory rather than nested in subfolders.
4. The directory is readable by the current user.

### CUDA out-of-memory

- Use `vits`.
- Lower `--input-size`.
- Reduce `--num-augmentations`.
- Close other GPU processes.
- Run on CPU only if the longer runtime is acceptable.

### Very low quality scores

Inspect the original images and quality maps. Common causes include severe
blur, over/underexposure, black borders, unusual field of view, compression
artifacts, or a mismatch between the selected model and dataset.

### Outputs are overwritten

Use a unique `--outdir` for each dataset and experiment. Keep the encoder,
augmentation count, seed, and important options in the experiment name or a
separate record.

## Reproducibility

The default seed is `14`. Set it explicitly when comparing experiments:

```bash
python run.py \
    --img-path ./images \
    --outdir ./results/seed14 \
    --seed 14
```

Exact numerical reproducibility can still depend on the PyTorch version,
hardware, CUDA/cuDNN implementation, and execution environment.

## Citation

If this repository contributes to your research, please cite the associated
paper when its final bibliographic information is available:

```bibtex
@article{liu2026depthineyes,
  title={Depth in Eyes: Anatomy-Aware Depth Cues for Boosting Retinal Image Analysis Tasks},
  author={Liu, Kai and others},
  year={2026},
  note={un-avaliable now}
}
```

Please also cite Depth Anything V2:

```bibtex
@article{yang2024depthanythingv2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv preprint arXiv:2406.09414},
  year={2024}
}
```

## License

This project is distributed under the Apache-2.0 license. See [LICENSE](LICENSE)
for the complete text.

## Acknowledgements

This project uses ideas and model components from
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
Please consult the upstream repository for the original model documentation,
pretrained-model details, and licensing information.
