# Pipeline Configuration Reference

## Default Parameters

The automated pipeline uses optimized parameters determined through extensive testing on fundus image datasets (REFUGE, ORIGA, PAPILA, G1020).

### Processing Parameters

```python
{
    'encoder': 'vitb',              # DepthAnything V2 model variant
    'num_augmentations': 3,         # Number of pixel-level augmentations
    'confidence_weight': 0.9,       # Weight for confidence score in combined metric
    'smoothness_weight': 0.1,       # Weight for smoothness score in combined metric
    'alpha': 1.0,                   # Confidence sensitivity parameter
    'beta': 15.0,                   # Smoothness sensitivity parameter
    'edge_threshold': 0.1,          # Edge detection threshold for smoothness
    'seed': 14                      # Random seed for reproducibility
}
```

### Parameter Details

#### Model Selection (`encoder`)

| Value | Description | Model Size | Speed | Quality |
|-------|-------------|------------|-------|---------|
| `vits` | Small variant | ~25M params | Fastest | Good |
| `vitb` | Base variant (default) | ~97M params | Moderate | Better |
| `vitl` | Large variant | ~335M params | Slowest | Best |

**Recommendation**: Use `vitb` for balance of speed and quality

#### Test-Time Augmentation (`num_augmentations`)

- **Range**: 0-10
- **Default**: 3
- **Effect**: More augmentations → better robustness but slower processing
- **Augmentation types**:
  1. GaussNoise
  2. GaussianBlur
  3. BrightnessContrast
  4. CLAHE
  5. ColorJitter
  6. HueSaturationValue
  7. RandomGamma
  8. MultiplicativeNoise
  9. ISONoise
  10. Sharpen
- **Plus**: Polar coordinate transformation (always applied)

**Recommendation**: 
- 0-1 augmentations: Fast quality check
- 3 augmentations: Production use (default)
- 5+ augmentations: Maximum robustness (slower)

#### Quality Weights

**Confidence Weight** (`confidence_weight`):
- **Range**: 0.0-1.0
- **Default**: 0.9
- **Effect**: Higher values prioritize ensemble agreement over smoothness
- **Use cases**:
  - 0.9-1.0: Standard depth estimation (emphasize consistency)
  - 0.7-0.9: Balance consistency and visual quality
  - 0.5-0.7: Emphasize smooth depth maps

**Smoothness Weight** (`smoothness_weight`):
- **Range**: 0.0-1.0
- **Default**: 0.1
- **Constraint**: `confidence_weight + smoothness_weight = 1.0`
- **Effect**: Higher values penalize artifacts more strongly

**Recommendation**: Keep default 0.9/0.1 ratio for most applications

#### Sensitivity Parameters

**Alpha** (`alpha`):
- **Range**: 0.1-10.0
- **Default**: 1.0
- **Effect**: Controls confidence score sensitivity to variance
- **Formula**: `confidence = 1 / (1 + alpha × variance)`
- **Higher alpha** → More strict (lower scores for similar variance)
- **Lower alpha** → More lenient (higher scores for similar variance)

**Beta** (`beta`):
- **Range**: 1.0-50.0
- **Default**: 15.0
- **Effect**: Controls smoothness penalty strength
- **Formula**: `smoothness = 1 / (1 + beta × TV_edge_aware)`
- **Higher beta** → Stricter smoothness requirements
- **Lower beta** → More tolerant of artifacts

**Edge Threshold** (`edge_threshold`):
- **Range**: 0.01-0.5
- **Default**: 0.1
- **Effect**: Threshold for edge detection in smoothness calculation
- **Higher values** → Fewer detected edges → stricter smoothness
- **Lower values** → More detected edges → preserve more detail

**Recommendation**: Use default values unless specific requirements

#### Random Seed (`seed`)

- **Default**: 14
- **Effect**: Ensures reproducible augmentation selection
- **Change if**: You want different augmentation combinations

---

## Quality Classification Thresholds

```python
{
    'Excellent': 0.75,  # High-quality, reliable
    'Good': 0.65,       # Good quality, suitable for most uses
    'Fair': 0.55,       # Acceptable, may need review
    'Poor': 0.55        # Below this = Poor quality
}
```

### Adjusting Thresholds

If you need different classification criteria, modify the `classify_quality()` function in generated analysis scripts:

```python
def classify_quality(score):
    """Classify quality based on score."""
    if score >= 0.80:      # More strict for Excellent
        return 'Excellent'
    elif score >= 0.70:    # Adjusted Good threshold
        return 'Good'
    elif score >= 0.60:    # Adjusted Fair threshold
        return 'Fair'
    else:
        return 'Poor'
```

---

## Output Configuration

### Directory Structure

```
output_dir/
├── Depth_Anything_V2/               # Fixed subdirectory
│   └── vitb_ensemble3_polar_mean/   # Naming: {encoder}_ensemble{aug}_polar_mean
│       ├── *_depth.png
│       ├── *_quality.txt
│       └── *_confidence.png
└── {DATASET}_processing_{timestamp}.log
```

### File Naming Convention

- **Depth maps**: `{original_name}_depth.png`
- **Quality reports**: `{original_name}_quality.txt`
- **Confidence maps**: `{original_name}_confidence.png`
- **Log files**: `{DATASET}_processing_{YYYYMMDD_HHMMSS}.log`

### Analysis Output Files

```
analysis_output_dir/
├── analyze_{dataset}_dataset.py                    # Auto-generated
├── export_{dataset}_scores.py                      # Auto-generated
├── {DATASET}_quality_scores_{timestamp}.csv        # Main CSV export
├── {DATASET}_Analysis_Report_{timestamp}.txt       # Detailed report
├── {DATASET}_poor_quality_samples_{timestamp}.txt  # Poor quality list
├── {dataset}_quality_analysis_{timestamp}.json     # JSON export
├── {dataset}_quality_analysis_visualization_{timestamp}.png  # Figure
└── {dataset}_quality_report_{timestamp}.txt        # Concise report
```

**Timestamp format**: `YYYYMMDD_HHMMSS` (e.g., `20260130_123456`)

---

## Performance Settings

### GPU Memory Optimization

If encountering CUDA out of memory errors:

1. **Reduce batch size** (internal to model, not directly configurable)
2. **Use smaller encoder**: Change `vitb` → `vits`
3. **Process fewer augmentations**: Reduce `num_augmentations`
4. **Process in batches**: Split dataset into smaller groups

### Processing Speed vs Quality Trade-offs

| Configuration | Speed | Quality | Use Case |
|---------------|-------|---------|----------|
| vits, aug=0 | Fastest | Basic | Quick check |
| vitb, aug=1 | Fast | Good | Rapid assessment |
| vitb, aug=3 | Moderate | Better | Production (default) |
| vitb, aug=5 | Slow | Best | High accuracy |
| vitl, aug=5 | Slowest | Maximum | Research |

---

## Statistical Analysis Configuration

### Visualization Settings

The generated analysis scripts create 6-panel figures:

1. **Combined score distribution** (histogram)
2. **Box plot comparison** (all three metrics)
3. **Confidence score distribution** (histogram)
4. **Confidence vs Smoothness** (scatter plot)
5. **Smoothness score distribution** (histogram)
6. **Quality classification** (pie chart)

**Figure size**: 18×12 inches  
**DPI**: 300 (publication quality)  
**Format**: PNG

### Statistics Computed

For each metric (combined, confidence, smoothness):
- Count
- Mean ± Standard deviation
- Median
- Range (min, max)
- Quartiles (Q1, Q3, IQR)
- Coefficient of variation (CV)
- Skewness
- Kurtosis

### Correlation Analysis

Pearson correlation coefficients computed between:
- Confidence vs Smoothness
- Confidence vs Combined
- Smoothness vs Combined

---

## Modifying Default Parameters

### Option 1: Edit Pipeline Script

Modify the `params` dictionary in `run_quality_pipeline.py`:

```python
class QualityAssessmentPipeline:
    def __init__(self, ...):
        ...
        self.params = {
            'encoder': 'vitb',           # Change to 'vits' or 'vitl'
            'num_augmentations': 5,      # Increase for more robustness
            'confidence_weight': 0.85,   # Adjust weight balance
            'seed': 42                   # Change seed
        }
```

### Option 2: Add Command-Line Arguments

Extend the argument parser in `run_quality_pipeline.py`:

```python
parser.add_argument('--num-augmentations', type=int, default=3,
                    help='Number of augmentations (default: 3)')
parser.add_argument('--confidence-weight', type=float, default=0.9,
                    help='Weight for confidence score (default: 0.9)')
```

Then use in `run_depth_estimation()`:

```python
cmd.extend(['--num-augmentations', str(self.params['num_augmentations'])])
```

---

## Environment Variables

The pipeline respects these environment variables:

```bash
# CUDA device selection
export CUDA_VISIBLE_DEVICES=0

# Python path for module imports
export PYTHONPATH=/path/to/Depth-Anything-V2-main:$PYTHONPATH

# Matplotlib backend (for headless servers)
export MPLBACKEND=Agg
```

---

## Logging Configuration

### Log File Format

```
📁 Input directory: /path/to/images
📁 Output directory: /path/to/results
⚙️  Encoder: vitb
⚙️  Augmentations: 3
Progress 1/500: image001.jpg
  Quality Scores:
    - Combined: 0.6842
    - Confidence: 0.6491
    - Smoothness: 0.9351
  ✓ Quality report saved: image001_quality.txt
  ✓ Confidence map saved: image001_confidence.png
Progress 2/500: image002.jpg
...
```

### Verbosity Levels

- **Standard**: Progress counter + quality scores
- **Verbose** (add to script): Include timing information
- **Quiet** (add to script): Only errors and final summary

---

## Integration with Other Tools

### Export to Other Formats

The pipeline generates CSV files compatible with:
- Excel / Google Sheets
- Pandas / R dataframes
- Statistical software (SPSS, SAS)
- Database import tools

### Downstream Analysis

JSON exports enable:
- Cross-dataset comparisons
- Longitudinal studies
- Meta-analysis
- Custom visualization tools

### Example: Load in Python

```python
import json
import pandas as pd

# Load analysis results
with open('refuge_quality_analysis_20260130.json') as f:
    data = json.load(f)

# Load CSV for detailed analysis
df = pd.read_csv('REFUGE_quality_scores_20260130.csv')
print(df.describe())
```

---

## Best Practices for Parameter Selection

1. **Start with defaults**: Validated on multiple fundus datasets
2. **Test on subset**: Try different parameters on 50-100 images first
3. **Validate results**: Check if quality scores match visual inspection
4. **Document changes**: Keep record of parameter modifications
5. **Consistency**: Use same parameters across related datasets

---

## Troubleshooting Parameter Issues

### All Scores Too High (>0.9)

**Possible causes**:
- Alpha too low → Increase to 2.0-5.0
- Beta too low → Increase to 20.0-30.0

### All Scores Too Low (<0.5)

**Possible causes**:
- Alpha too high → Decrease to 0.5-1.0
- Beta too high → Decrease to 10.0-15.0
- Poor image quality → Check input images

### High Variance in Scores

**Normal for**:
- Mixed-quality datasets
- Multiple acquisition devices
- Different imaging conditions

**Investigate if**:
- Single-source dataset shows high variance
- Bimodal distribution without clear cause

---

## Version Compatibility

| Pipeline Version | DepthAnything V2 | Python | PyTorch |
|------------------|------------------|--------|---------|
| 1.0 | v2.0+ | 3.8+ | 2.0+ |

**Tested on**:
- Ubuntu 20.04/22.04
- CUDA 11.8, 12.1
- Python 3.11
- PyTorch 2.0.1

---

**Last Updated**: January 2026  
**Configuration Version**: 1.0
