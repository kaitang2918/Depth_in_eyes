# Automated Quality Assessment Pipeline for Fundus Image Depth Estimation

**Version:** 1.0  
**Date:** January 2026  
**Author:** LIU Kai, et al.
**Organization**: 
1. Department of Computer Science, City University of Hong Kong
2. Joint Shantou International Eye Center of The Shantou University & The Chinese University of Hong Kong

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Pipeline Components](#pipeline-components)
3. [Quality Metrics](#quality-metrics)
4. [Installation & Requirements](#installation--requirements)
5. [Quick Start](#quick-start)
6. [Detailed Usage](#detailed-usage)
7. [Output Files](#output-files)
8. [Advanced Configuration](#advanced-configuration)
9. [Troubleshooting](#troubleshooting)
10. [Examples](#examples)

---

## 🎯 Overview

This automated pipeline provides end-to-end quality assessment for depth estimation from fundus images using **DepthAnything V2** with Test-Time Augmentation (TTA). 

### Key Features

- ✅ **Fully Automated**: One command processes entire dataset from images to analysis reports
- 📊 **Comprehensive Quality Metrics**: Confidence scores + Edge-aware smoothness
- 🔄 **Test-Time Augmentation**: 3 pixel-level augmentations + polar coordinate transformation
- 📈 **Statistical Analysis**: Detailed statistics, visualizations, and quality classifications
- 💾 **Multiple Export Formats**: CSV, JSON, TXT reports, PNG visualizations
- ⚙️ **Highly Configurable**: Customizable paths and parameters
- 🔁 **Reusable**: Easy to apply to new datasets with minimal configuration

### What It Does

1. **Depth Estimation** with ensemble TTA (4 augmented predictions per image)
2. **Quality Assessment** using confidence and smoothness metrics
3. **Statistical Analysis** with comprehensive visualizations
4. **Export** results to multiple formats (CSV, JSON, TXT, PNG)

---

## 🧩 Pipeline Components

### 1. Depth Estimation Module (`run_with_quality.py`)

- **Model**: DepthAnything V2 (ViT-B encoder)
- **Input Size**: 518×518 pixels
- **Augmentations**:
  - 3 pixel-level augmentations (GaussNoise, GaussianBlur, BrightnessContrast, etc.)
  - 1 mandatory polar coordinate transformation
- **Ensemble**: Mean aggregation across 4 depth predictions

### 2. Quality Assessment Module

#### Quality Metrics:
- **Confidence Score** (weight: 0.9): Measures ensemble agreement via variance
  - Formula: `1 / (1 + α × σ²)` where α=1.0
  - Higher values indicate more consistent predictions
  
- **Edge-Aware Smoothness** (weight: 0.1): Penalizes artifacts while allowing natural edges
  - Formula: `1 / (1 + β × TV_edge_aware)` where β=15.0
  - Uses Sobel edge detection with threshold=0.1
  
- **Combined Score**: Weighted sum of confidence (90%) and smoothness (10%)

### 3. Analysis Module (`analyze_*_dataset.py`)

Generates:
- Comprehensive statistics (mean, std, median, quartiles, CV, skewness, kurtosis)
- Quality classification (Excellent ≥0.75, Good 0.65-0.75, Fair 0.55-0.65, Poor <0.55)
- Correlation analysis between metrics
- Top 10 highest/lowest quality samples
- Multi-panel visualizations (6 plots)

### 4. Export Module (`export_*_scores.py`)

Produces:
- CSV file with all scores and quality levels
- Detailed analysis report (TXT)
- Poor quality samples list
- JSON export with complete statistics

---

## 🔬 Quality Metrics

### Confidence Score

Measures the **agreement** between multiple augmented predictions:
- **High confidence** (>0.7): Consistent predictions across augmentations
- **Medium confidence** (0.5-0.7): Moderate variance in predictions
- **Low confidence** (<0.5): High disagreement, uncertain depth estimation

### Edge-Aware Smoothness Score

Evaluates **depth map quality** while preserving natural structures:
- **High smoothness** (>0.95): Clean depth maps with minimal artifacts
- **Medium smoothness** (0.90-0.95): Acceptable quality with minor noise
- **Low smoothness** (<0.90): Significant artifacts or noise

### Combined Quality Score

Final score combining both metrics (90% confidence + 10% smoothness):
- **Excellent** (≥0.75): High-quality depth estimation, reliable for downstream tasks
- **Good** (0.65-0.75): Good quality, suitable for most applications
- **Fair** (0.55-0.65): Acceptable quality, may need review
- **Poor** (<0.55): Low quality, should be flagged or excluded

---

## 📦 Installation & Requirements

### System Requirements

- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **RAM**: 16GB+ recommended for large datasets
- **Storage**: ~2GB per 1000 images (including depth maps and quality reports)

### Python Dependencies

```bash
# Core dependencies
torch>=2.0.0
torchvision
opencv-python
numpy
matplotlib
scipy
albumentations
Pillow

# DepthAnything V2 model
# (Already included in the repository)
```

### Installation

```bash
# Navigate to the Depth-Anything-V2-main directory
cd /path/to/Depth-Anything-V2-main/

# The Automated_Quality_Assessment_Pipeline directory contains:
# - run_quality_pipeline.py (main script)
# - README.md (this file)
```

**Note**: The pipeline automatically uses the existing `run_with_quality.py` and quality metrics modules from the `quality_metrics_dev` directory.

---

## 🚀 Quick Start

### Basic Usage

**Method 1: Easy Script (Recommended for Beginners)** ⭐

Edit the configuration and run:

```bash
# 1. Edit parameters (dataset name, paths)
nano run_single_dataset.sh

# 2. Run the script
./run_single_dataset.sh
```

**Method 2: Command Line (Advanced Users)**

Process a new dataset with one command:

```bash
python run_quality_pipeline.py \
    --dataset MY_DATASET \
    --img-path /path/to/images \
    --output /path/to/results/MY_DATASET_Quality
```

### What Happens

1. ✅ Validates input directory and counts images
2. ✅ Creates output directories
3. ✅ Processes all images with depth estimation + quality assessment
4. ✅ Generates analysis scripts (dataset-specific)
5. ✅ Runs statistical analysis
6. ✅ Exports results to CSV, JSON, TXT, PNG

### Expected Runtime

- **Processing**: ~0.15-0.25 seconds per image (with GPU)
- **Analysis**: <30 seconds for most datasets
- **Total**: ~1-2 minutes for 500 images

---

## 📖 Detailed Usage

### Convenience Scripts

For easier usage, two shell scripts are provided:

#### 1. Single Dataset Processing (`run_single_dataset.sh`) ⭐

**Purpose**: Process one dataset by editing configuration in the script (no long command-line typing)

**Usage**:
```bash
# 1. Edit configuration at top of script
nano run_single_dataset.sh

# Edit these variables:
DATASET_NAME="YOUR_DATASET"
IMG_PATH="/path/to/images"
OUTPUT_DIR="/path/to/results"
ANALYSIS_OUTPUT_DIR=""  # Optional
PYTHON_BIN="/path/to/python"  # Optional

# 2. Run script
./run_single_dataset.sh

# 3. Confirm when prompted
```

**Features**:
- ✅ Easy configuration by editing file
- ✅ No need to type long paths
- ✅ Validates input before running
- ✅ Shows image count
- ✅ Asks for confirmation
- ✅ Provides next steps after completion

#### 2. Batch Processing (`batch_process_example.sh`)

**Purpose**: Process multiple datasets in sequence

**Usage**:
```bash
# 1. Edit dataset list in script
nano batch_process_example.sh

# 2. Run batch processing
./batch_process_example.sh
```

---

### Command-Line Arguments

```bash
python run_quality_pipeline.py [OPTIONS]
```

#### Required Arguments

| Argument | Description | Example |
|----------|-------------|---------|
| `--dataset` | Dataset name (used for file naming) | `REFUGE`, `ORIGA`, `NEW_DATASET` |
| `--img-path` | Path to input images directory | `/data/REFUGE/images` |
| `--output` | Output directory for all results | `/results/REFUGE_Quality` |

#### Optional Arguments

| Argument | Description | Default | Example |
|----------|-------------|---------|---------|
| `--analysis-output` | Separate directory for analysis results | Same as `--output` | `/analysis/REFUGE` |
| `--python-bin` | Path to Python interpreter | System python | `/opt/python3.11/bin/python` |

### Input Requirements

#### Image Directory Structure

```
img-path/
├── image001.jpg
├── image002.jpg
├── image003.png
└── ...
```

**Supported formats**: JPG, JPEG, PNG, BMP, TIF, TIFF (case-insensitive)

**Image requirements**:
- Fundus images (color or grayscale)
- Reasonable quality (not too blurry or dark)
- Any resolution (will be resized to 518×518 internally)

---

## 📂 Output Files

### Directory Structure

```
output_dir/
├── Depth_Anything_V2/
│   └── vitb_ensemble3_polar_mean/
│       ├── image001_depth.png          # Depth map (grayscale)
│       ├── image001_quality.txt        # Quality scores (text)
│       ├── image001_confidence.png     # Confidence map (heatmap)
│       ├── image002_depth.png
│       └── ...
└── DATASET_processing_20260130_123456.log  # Processing log
```

### Analysis Results (in analysis_output_dir)

```
analysis_output_dir/
├── analyze_dataset_dataset.py              # Auto-generated analysis script
├── export_dataset_scores.py                # Auto-generated export script
├── DATASET_quality_scores_20260130.csv     # All scores in CSV format
├── DATASET_Analysis_Report_20260130.txt    # Detailed text report
├── DATASET_poor_quality_samples_20260130.txt  # Poor quality list
├── dataset_quality_analysis_20260130.json  # Complete JSON export
├── dataset_quality_analysis_visualization_20260130.png  # 6-panel figure
└── dataset_quality_report_20260130.txt     # Concise text report
```

### File Descriptions

#### 1. Depth Maps (`*_depth.png`)
- Grayscale depth estimation
- Darker = closer, Brighter = farther
- Resolution: original image size

#### 2. Quality Scores (`*_quality.txt`)
```
Quality Scores:
Combined Score: 0.6842
Confidence Score: 0.6491
Smoothness Score: 0.9351
```

#### 3. Confidence Maps (`*_confidence.png`)
- Color heatmap showing prediction uncertainty
- Blue/green = high confidence, Yellow/red = low confidence

#### 4. CSV Export (`*_quality_scores.csv`)
```csv
sample,combined_score,confidence_score,smoothness_score,quality_level
image001,0.684200,0.649100,0.935100,Good
image002,0.756300,0.723400,0.952900,Excellent
...
```

#### 5. Visualization (`*_quality_analysis_visualization.png`)

6-panel figure containing:
- **Panel 1**: Combined score distribution (histogram)
- **Panel 2**: Box plot comparison (combined, confidence, smoothness)
- **Panel 3**: Confidence score distribution
- **Panel 4**: Confidence vs Smoothness scatter plot
- **Panel 5**: Smoothness score distribution
- **Panel 6**: Quality classification pie chart

#### 6. JSON Export (`*_quality_analysis.json`)

Complete analysis results including:
- Statistics for all three metrics
- Quality classification counts
- Correlation coefficients
- Top 10 and bottom 10 samples

#### 7. Analysis Report (`*_Analysis_Report.txt`)

Comprehensive text report with:
- Score statistics (mean, std, median, range, quartiles, CV, skewness, kurtosis)
- Quality distribution percentages
- Top 10 highest quality samples
- Bottom 10 lowest quality samples
- Correlation analysis

---

## ⚙️ Advanced Configuration

### Modifying Processing Parameters

The pipeline uses optimized parameters by default. To modify them, edit the `params` dictionary in `run_quality_pipeline.py`:

```python
self.params = {
    'encoder': 'vitb',              # Model size: vitb, vitl, vits
    'num_augmentations': 3,         # Number of pixel augmentations (0-10)
    'confidence_weight': 0.9,       # Weight for confidence score (0-1)
    'smoothness_weight': 0.1,       # Weight for smoothness score (0-1)
    'alpha': 1.0,                   # Confidence sensitivity
    'beta': 15.0,                   # Smoothness sensitivity
    'edge_threshold': 0.1,          # Edge detection threshold
    'seed': 14                      # Random seed for reproducibility
}
```

### Processing Only (Skip Analysis)

If you only want to run depth estimation without analysis:

```python
pipeline = QualityAssessmentPipeline(...)
pipeline.run_depth_estimation()
# Skip analysis and export steps
```

### Batch Processing Multiple Datasets

Create a shell script:

```bash
#!/bin/bash

datasets=("REFUGE" "ORIGA" "PAPILA" "G1020")
base_img="/data"
base_out="/results"

for dataset in "${datasets[@]}"; do
    echo "Processing $dataset..."
    python run_quality_pipeline.py \
        --dataset $dataset \
        --img-path $base_img/$dataset/images \
        --output $base_out/${dataset}_Quality_Assessment
done
```

---

## 🔧 Troubleshooting

### Common Issues

#### 1. "No images found in directory"

**Cause**: Unsupported file format or wrong directory path

**Solution**:
- Check directory path is correct
- Verify images have supported extensions (.jpg, .png, etc.)
- Ensure images are directly in the directory (not in subdirectories)

#### 2. "CUDA out of memory"

**Cause**: GPU memory insufficient for batch processing

**Solution**:
- Reduce image resolution before processing
- Process smaller batches
- Use CPU mode (will be slower)

#### 3. "Processing script not found"

**Cause**: Pipeline cannot find `run_with_quality.py` in `quality_metrics_dev/`

**Solution**:
- Ensure you're running from the correct directory
- Check that `quality_metrics_dev/run_with_quality.py` exists
- Verify file paths in the pipeline script

#### 4. Analysis shows very low quality scores

**Possible reasons**:
- Images are too dark or too bright
- Images contain significant artifacts
- Resolution is too low
- Images are not fundus images

**Investigation**:
- Check confidence maps to see uncertainty regions
- Review poor quality samples list
- Manually inspect flagged images

### Performance Optimization

#### For Large Datasets (>1000 images)

1. **Use permanent storage** to avoid data loss:
   ```bash
   --output /permanent/storage/path
   ```

2. **Monitor progress** by checking log file:
   ```bash
   tail -f DATASET_processing_*.log
   ```

3. **Process in stages** if system resources are limited:
   - Process depth estimation first
   - Run analysis separately

#### For Multiple Runs

- Set `--analysis-output` to a shared directory to consolidate reports
- Use descriptive dataset names to avoid confusion
- Keep log files for troubleshooting

---

## 📚 Examples

### Example 1: Basic Usage

Process REFUGE dataset:

```bash
python run_quality_pipeline.py \
    --dataset REFUGE \
    --img-path /home/user/data/REFUGE/images \
    --output /home/user/results/REFUGE_Quality
```

**Expected output**:
```
Found 1200 images in /home/user/data/REFUGE/images
Output directory: /home/user/results/REFUGE_Quality
Analysis results: /home/user/results/REFUGE_Quality

STEP 1: DEPTH ESTIMATION WITH QUALITY ASSESSMENT
Processing 1200 images...
Progress 1/1200: image001.jpg
...
✓ Depth estimation complete in 5.42 minutes

STEP 2: CREATING ANALYSIS SCRIPTS
✓ Created analysis script: analyze_refuge_dataset.py
✓ Created export script: export_refuge_scores.py

STEP 3: RUNNING QUALITY ANALYSIS
...
✓ Analysis complete

STEP 4: EXPORTING RESULTS TO CSV
...
✓ Export complete

PIPELINE COMPLETE
✓ Dataset: REFUGE
✓ Images processed: 1200
✓ Depth maps: /home/user/results/REFUGE_Quality/Depth_Anything_V2/vitb_ensemble3_polar_mean
✓ Analysis results: /home/user/results/REFUGE_Quality
```

### Example 2: Separate Analysis Directory

Process ORIGA with analysis results in different location:

```bash
python run_quality_pipeline.py \
    --dataset ORIGA \
    --img-path /data/ORIGA/All/images \
    --output /results/ORIGA_Depth_Maps \
    --analysis-output /analysis_reports/ORIGA
```

**Use case**: Keep depth maps on fast storage, analysis reports on network storage

### Example 3: Custom Python Environment

Process G1020 with conda environment:

```bash
python run_quality_pipeline.py \
    --dataset G1020 \
    --img-path /data/G1020/images \
    --output /results/G1020_Quality \
    --python-bin /home/user/miniconda3/envs/depth/bin/python
```

**Use case**: Use specific Python version or isolated environment

### Example 4: Quick Quality Check

For a small test set (50 images):

```bash
# Create test directory with 50 samples
mkdir -p /data/test_samples
cp /data/REFUGE/images/*.jpg /data/test_samples/ | head -50

# Run pipeline
python run_quality_pipeline.py \
    --dataset TEST_RUN \
    --img-path /data/test_samples \
    --output /tmp/test_results
```

**Expected runtime**: <1 minute

---

## 📊 Interpreting Results

### Quality Score Interpretation

#### High-Quality Samples (Combined ≥ 0.75)
- **Characteristics**:
  - Clear fundus images with good contrast
  - Well-defined optic disc and vessels
  - Minimal artifacts or noise
  - Consistent depth predictions across augmentations
  
- **Recommended use**: 
  - Training data for downstream tasks
  - Gold standard for comparison
  - Clinical decision support

#### Good Quality Samples (0.65 ≤ Combined < 0.75)
- **Characteristics**:
  - Acceptable image quality
  - Some minor artifacts or noise
  - Generally consistent predictions
  
- **Recommended use**:
  - Suitable for most analysis tasks
  - Can be used for training with data augmentation
  - May need visual inspection for critical applications

#### Fair Quality Samples (0.55 ≤ Combined < 0.65)
- **Characteristics**:
  - Moderate quality issues
  - Some prediction uncertainty
  - May have lighting or focus problems
  
- **Recommended use**:
  - Review before using in critical applications
  - Consider re-acquisition if possible
  - Use with caution for training

#### Poor Quality Samples (Combined < 0.55)
- **Characteristics**:
  - Significant quality issues
  - High prediction uncertainty
  - May have severe artifacts, blur, or exposure problems
  
- **Recommended action**:
  - Exclude from analysis
  - Flag for manual review
  - Consider re-acquisition
  - Investigate systematic issues if many samples are poor

### Statistical Analysis

#### Mean Score
- **Dataset-level quality indicator**
- Compare across datasets to identify systematic differences
- REFUGE typically shows higher mean (0.68) than ORIGA (0.59)

#### Standard Deviation
- **Consistency indicator**
- Low std (0.05-0.06): Uniform quality across dataset
- High std (>0.08): Mixed quality, needs careful review

#### Quality Distribution
- **Ideal distribution**: Most samples in Good/Fair categories
- **Red flags**:
  - >30% Poor quality → Systematic acquisition issues
  - <5% Excellent → Suboptimal imaging conditions
  - Bimodal distribution → Mixed sources or conditions

#### Correlation Analysis
- **Confidence vs Smoothness**: Typically weak negative correlation (-0.2 to -0.3)
  - This is expected: uncertain predictions may appear smoother due to averaging
- **Confidence vs Combined**: Very strong correlation (>0.99)
  - Shows confidence is the dominant factor in combined score
- **Smoothness vs Combined**: Weak correlation
  - Smoothness acts as a secondary refinement metric

---

## 🔄 Reusing for New Datasets

### Step-by-Step Guide

1. **Prepare your images**:
   ```bash
   # Organize images in a single directory
   ls /path/to/NEW_DATASET/images/
   # Should show: image1.jpg, image2.jpg, ...
   ```

2. **Run the pipeline**:
   ```bash
   python Automated_Quality_Assessment_Pipeline/run_quality_pipeline.py \
       --dataset NEW_DATASET \
       --img-path /path/to/NEW_DATASET/images \
       --output /path/to/results/NEW_DATASET_Quality
   ```

3. **Wait for completion** (monitor log file):
   ```bash
   tail -f /path/to/results/NEW_DATASET_Quality/NEW_DATASET_processing_*.log
   ```

4. **Review results**:
   ```bash
   # Check analysis report
   cat /path/to/results/NEW_DATASET_Quality/NEW_DATASET_Analysis_Report_*.txt
   
   # View visualization
   xdg-open /path/to/results/NEW_DATASET_Quality/new_dataset_quality_analysis_visualization_*.png
   
   # Check poor quality samples
   cat /path/to/results/NEW_DATASET_Quality/NEW_DATASET_poor_quality_samples_*.txt
   ```

### Template for Batch Processing

Save as `process_all_datasets.sh`:

```bash
#!/bin/bash

# Configuration
PYTHON_BIN="/home/user/python3.11/bin/python"
PIPELINE_SCRIPT="Automated_Quality_Assessment_Pipeline/run_quality_pipeline.py"
BASE_DATA_DIR="/data"
BASE_RESULTS_DIR="/results"

# Define datasets
declare -A DATASETS
DATASETS=(
    ["REFUGE"]="REFUGE/All"
    ["ORIGA"]="ORIGA/All"
    ["PAPILA"]="PAPILA/Processed/Expert1"
    ["G1020"]="G1020/All"
    ["NEW_DATASET"]="NEW_DATASET"
)

# Process each dataset
for dataset in "${!DATASETS[@]}"; do
    echo "=========================================="
    echo "Processing: $dataset"
    echo "=========================================="
    
    IMG_PATH="$BASE_DATA_DIR/${DATASETS[$dataset]}/images"
    OUTPUT_DIR="$BASE_RESULTS_DIR/${dataset}_Quality_Assessment_Aug3_Weight09"
    
    if [ ! -d "$IMG_PATH" ]; then
        echo "WARNING: Image directory not found: $IMG_PATH"
        continue
    fi
    
    $PYTHON_BIN $PIPELINE_SCRIPT \
        --dataset $dataset \
        --img-path "$IMG_PATH" \
        --output "$OUTPUT_DIR" \
        --python-bin "$PYTHON_BIN"
    
    if [ $? -eq 0 ]; then
        echo "✓ $dataset completed successfully"
    else
        echo "✗ $dataset failed"
    fi
    
    echo ""
done

echo "All datasets processed!"
```

Make executable and run:
```bash
chmod +x process_all_datasets.sh
./process_all_datasets.sh
```

---

## 📝 Best Practices

### Before Processing

1. ✅ **Verify image quality**: Ensure input images are fundus images with reasonable quality
2. ✅ **Check disk space**: Allow ~2GB per 1000 images
3. ✅ **Use permanent storage**: Avoid temporary directories that may be cleared
4. ✅ **Descriptive naming**: Use clear dataset names for easy identification

### During Processing

1. ✅ **Monitor progress**: Check log files periodically
2. ✅ **System resources**: Ensure GPU is not overloaded
3. ✅ **Backup**: Consider backing up results for large datasets

### After Processing

1. ✅ **Review statistics**: Check mean scores and quality distribution
2. ✅ **Inspect poor quality**: Review flagged samples manually
3. ✅ **Compare datasets**: Use JSON exports for cross-dataset comparison
4. ✅ **Document**: Keep notes on processing dates and any issues encountered

### For Publications

1. ✅ **Report parameters**: Include all processing parameters in methods section
2. ✅ **Quality metrics**: Report mean ± std for all three scores
3. ✅ **Quality distribution**: Include percentage breakdown by quality level
4. ✅ **Exclusion criteria**: Document which samples were excluded and why
5. ✅ **Reproducibility**: Save pipeline version and all parameters

---

## 📊 Performance Benchmarks

### Processing Speed (with NVIDIA GPU)

| Dataset | Images | GPU | Time | Speed |
|---------|--------|-----|------|-------|
| REFUGE | 1200 | V100 | 4.5 min | 0.22 sec/img |
| ORIGA | 650 | V100 | 2.4 min | 0.22 sec/img |
| G1020 | 778 | V100 | 2.0 min | 0.15 sec/img |
| PAPILA | 488 | V100 | 1.8 min | 0.22 sec/img |

### Analysis Speed

| Task | Dataset Size | Time |
|------|--------------|------|
| Statistical Analysis | 1200 samples | ~10 sec |
| Visualization | 1200 samples | ~15 sec |
| CSV Export | 1200 samples | ~5 sec |

### Storage Requirements

| Component | Size per Image |
|-----------|----------------|
| Depth map (PNG) | ~50-100 KB |
| Quality report (TXT) | ~0.5 KB |
| Confidence map (PNG) | ~50-150 KB |
| **Total per image** | **~100-250 KB** |

For 1000 images: **~100-250 MB**

---

## 🆘 Support & Contact

### Getting Help

1. **Check this README** for common issues and solutions
2. **Review log files** for error messages
3. **Inspect output files** to identify where pipeline failed
4. **Test with small subset** to isolate issues

### Reporting Issues

When reporting issues, please include:
- Command used
- Full error message
- Log file content
- System information (OS, GPU, Python version)
- Sample images (if relevant)

---

## 📜 Citation

If you use this pipeline in your research, please cite:

```bibtex
@article{depth_quality_assessment_2026,
  title={Automated Quality Assessment for Fundus Image Depth Estimation},
  author={LIU Kai, et al},
  journal={IEEE TMI},
  year={2026}
}
```

Also cite the DepthAnything V2 model:

```bibtex
@article{depth_anything_v2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv:2406.09414},
  year={2024}
}
```

---

## 📄 License

This pipeline is provided under the same license as the Depth-Anything-V2 project.

---

## 🔄 Version History

### Version 1.0 (January 2026)
- Initial release
- Complete automated pipeline
- Support for multiple datasets
- Comprehensive analysis and export
- Optimized parameters (aug=3, weight=0.9, seed=14)

---

## 📚 Additional Resources

### Related Documentation

- **DepthAnything V2**: [Original repository](https://github.com/DepthAnything/Depth-Anything-V2)
- **Quality Metrics**: See `depth_quality_metrics.py` in `quality_metrics_dev/`
- **Test-Time Augmentation**: See `run_with_quality.py` implementation

### Recommended Reading

1. **Monocular Depth Estimation**: Understanding single-image depth prediction
2. **Test-Time Augmentation**: Improving prediction robustness
3. **Quality Metrics**: Confidence and smoothness in depth estimation
4. **Fundus Image Analysis**: Domain-specific considerations

---

**End of Documentation**

For questions or suggestions, please refer to the project repository or contact the maintainers.
