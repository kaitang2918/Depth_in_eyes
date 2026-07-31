#!/bin/bash

################################################################################
# Depth Estimation Configuration Script for Fundus Images
# 
# This script provides an easy way to run depth estimation with customizable
# parameters. Simply modify the parameters below and run:
#   bash run_depth_estimation.sh
################################################################################

# =============================================================================
# PYTHON ENVIRONMENT
# =============================================================================

# Python interpreter path
PYTHON_ENV="/home/featurize/work/python3.11/bin/python"

# =============================================================================
# BASIC CONFIGURATION
# =============================================================================

# Dataset paths
DATASET=G1020 ### G1020 ORIGA REFUGE PAPILA RIM-ONE

# #G1020
# IMG_PATH="/home/featurize/data/G1020/Extration_vision/All/images"
# OUTDIR="/home/featurize/data/G1020/Extration_vision/All/Depth_prediction_all_V3/Quality_Maps"

case "$DATASET" in
    "G1020")
        IMG_PATH="/home/featurize/data/G1020/Extration_vision/All/images"
        OUTDIR="/home/featurize/data/G1020/Extration_vision/All/Depth_prediction_all_V3/Quality_Maps_test"
        ;;
    "ORIGA")
        IMG_PATH="/home/featurize/data/ORIGA/process_in_node2/ROI_region_200/process/images"
        OUTDIR="/home/featurize/data/ORIGA/process_in_node2/ROI_region_200/process/Depth_prediction_all_V3/Quality_Maps"
        ;;
    "PAPILA")
        IMG_PATH="/home/featurize/data/PAPILA/Processed/Expert1/images"
        OUTDIR="/home/featurize/data/PAPILA/Processed/Expert1/Depth_prediction_all_V3/Quality_Maps"
        ;;
    "REFUGE")
        IMG_PATH="/home/featurize/data/REFUGE/All/images"
        OUTDIR="/home/featurize/data/REFUGE/All/Depth_prediction_all_V3/Quality_Maps"
        ;;
    "CUSTOM")
        IMG_PATH="$CUSTOM_IMG_PATH"
        OUTDIR="$CUSTOM_OUTDIR"
        ;;
    *)
        echo "ERROR: Unknown dataset '$DATASET'"
        echo "Valid options: G1020, ORIGA, PAPILA, REFUGE, CUSTOM"
        exit 1
        ;;
esac


# Model configuration
ENCODER="vitb"  # Options: vits, vitb, vitl, vitg
INPUT_SIZE=256  # Default: 518, increase for finer details, decrease for speed


# =============================================================================
# ENSEMBLE & AUGMENTATION CONFIGURATION
# =============================================================================

# Ensemble settings
NUM_AUGMENTATIONS=3     # Number of augmented versions for ensemble 
ENSEMBLE_METHOD="mean"  # Options: mean, median


# Note: PIXEL-LEVEL augmentations only (harmful geometric transforms removed for better quality)
# Included: GaussNoise, GaussianBlur, RandomBrightnessContrast, HueSaturationValue, 
#           MultiplicativeNoise, ISONoise
# REMOVED: Rotate, HorizontalFlip (had adverse effects on depth quality)

# Polar transformation (helps with circular fundus structures)
USE_POLAR=true               # Set to true to include polar transformation branch
POLAR_CENTER_METHOD="center"  # Options: center, brightness

# =============================================================================
# POST-PROCESSING CONFIGURATION
# =============================================================================

# Background masking (removes black background in fundus images)
MASK_BACKGROUND=false  # Set to true to mask background regions
BG_THRESHOLD=10        # Background detection threshold (adjust if needed)

# =============================================================================
# QUALITY ASSESSMENT CONFIGURATION
# =============================================================================

# Quality assessment (computes confidence and smoothness metrics)
COMPUTE_QUALITY=true      # Set to true to compute quality scores for each depth map
USE_EDGE_AWARE=false       # Use edge-aware smoothness (considers image edges)
SAVE_QUALITY_VIZ=true    # Save confidence map visualizations (deprecated, use SAVE_SUB_QUALITY_MAPS)
SAVE_SUB_QUALITY_MAPS=true  # Save confidence and smoothness map visualizations (sub-components)
SAVE_QUALITY_SUMMARY=true   # Save quality scores to CSV summary file (quality_summary.csv)

# Quality metric parameters (advanced)
QUALITY_ALPHA=1.0        # Confidence sensitivity parameter (default=1.0)
QUALITY_BETA=15.0        # Smoothness sensitivity (15.0 for edge-aware, 10.0 for standard)
EDGE_THRESHOLD=0.1       # Edge detection threshold for edge-aware smoothness
CONFIDENCE_WEIGHT=0.9    # Weight for confidence score (default=0.6)
SMOOTHNESS_WEIGHT=0.1    # Weight for smoothness score (default=0.4)

# Pixel-level quality map settings
COMPUTE_QUALITY_MAP=true           # Compute pixel-level quality map (requires COMPUTE_QUALITY=true)
SAVE_QUALITY_MAP_VIZ=true          # Save quality map visualization as PNG and NPY
QUALITY_MAP_CONF_WEIGHT=0.9        # Weight for confidence in quality map (default=0.9)
QUALITY_MAP_SMOOTH_WEIGHT=0.1      # Weight for smoothness in quality map (default=0.1)

# Note: All depth results are saved regardless of quality score.
# Quality scores help filter samples during training (e.g., exclude samples with score < 0.5)

# =============================================================================
# REPRODUCIBILITY CONFIGURATION
# =============================================================================

# Random seed for reproducibility
RANDOM_SEED=14  # Default=14, change to get different augmentation variations

# =============================================================================
# EXAMPLE CONFIGURATIONS (uncomment to use)
# =============================================================================

# Example 1: Basic inference (fastest)
# NUM_AUGMENTATIONS=1
# USE_POLAR=false
# MASK_BACKGROUND=false



# =============================================================================
# BUILD AND RUN COMMAND
# =============================================================================

# Build the command
CMD="$PYTHON_ENV run.py --encoder $ENCODER --img-path \"$IMG_PATH\" --outdir \"$OUTDIR\" --input-size $INPUT_SIZE"

# Add random seed
CMD="$CMD --seed $RANDOM_SEED"

# Add ensemble parameters
if [ "$NUM_AUGMENTATIONS" -gt 1 ]; then
    CMD="$CMD --num-augmentations $NUM_AUGMENTATIONS --ensemble-method $ENSEMBLE_METHOD"
fi

# Add polar transformation
if [ "$USE_POLAR" = true ]; then
    CMD="$CMD --use-polar --polar-center-method $POLAR_CENTER_METHOD"
fi

# Add background masking
if [ "$MASK_BACKGROUND" = true ]; then
    CMD="$CMD --mask-background --bg-threshold $BG_THRESHOLD"
fi

# Add quality assessment parameters
if [ "$COMPUTE_QUALITY" = true ]; then
    CMD="$CMD --compute-quality"
    CMD="$CMD --quality-alpha $QUALITY_ALPHA --quality-beta $QUALITY_BETA"
    CMD="$CMD --confidence-weight $CONFIDENCE_WEIGHT --smoothness-weight $SMOOTHNESS_WEIGHT"
    
    if [ "$USE_EDGE_AWARE" = true ]; then
        CMD="$CMD --use-edge-aware --edge-threshold $EDGE_THRESHOLD"
    fi
    
    if [ "$SAVE_QUALITY_VIZ" = true ]; then
        CMD="$CMD --save-quality-viz"
    fi
    
    if [ "$SAVE_SUB_QUALITY_MAPS" = true ]; then
        CMD="$CMD --save-sub-quality-maps"
    fi
    
    if [ "$SAVE_QUALITY_SUMMARY" = true ]; then
        CMD="$CMD --save-quality-summary"
    fi
    
    # Add pixel-level quality map parameters
    if [ "$COMPUTE_QUALITY_MAP" = true ]; then
        CMD="$CMD --compute-quality-map"
        CMD="$CMD --quality-map-conf-weight $QUALITY_MAP_CONF_WEIGHT"
        CMD="$CMD --quality-map-smooth-weight $QUALITY_MAP_SMOOTH_WEIGHT"
        
        if [ "$SAVE_QUALITY_MAP_VIZ" = true ]; then
            CMD="$CMD --save-quality-map-viz"
        fi
    fi
fi

# Add output format options
if [ "$PRED_ONLY" = true ]; then
    CMD="$CMD --pred-only"
fi

if [ "$GRAYSCALE" = true ]; then
    CMD="$CMD --grayscale"
fi

# =============================================================================
# EXECUTE
# =============================================================================

echo "=================================="
echo "Depth Estimation Configuration"
echo "=================================="
echo "Dataset Path: $IMG_PATH"
echo "Output Directory: $OUTDIR"
echo "Model: $ENCODER"
echo "Input Size: $INPUT_SIZE"
echo "Random Seed: $RANDOM_SEED"
echo "Augmentations: $NUM_AUGMENTATIONS ($ENSEMBLE_METHOD)"
echo "Polar Transform: $USE_POLAR"
echo "Background Masking: $MASK_BACKGROUND"
echo "Quality Assessment: $COMPUTE_QUALITY"
if [ "$COMPUTE_QUALITY" = true ]; then
    echo "  - Edge-Aware: $USE_EDGE_AWARE"
    echo "  - Save Viz: $SAVE_QUALITY_VIZ"
    echo "  - Save Sub-Maps: $SAVE_SUB_QUALITY_MAPS"
    echo "  - Save CSV Summary: $SAVE_QUALITY_SUMMARY"
    echo "  - Weights: Conf=$CONFIDENCE_WEIGHT, Smooth=$SMOOTHNESS_WEIGHT"
    echo "  - Quality Map: $COMPUTE_QUALITY_MAP"
    if [ "$COMPUTE_QUALITY_MAP" = true ]; then
        echo "    * Save Map Viz: $SAVE_QUALITY_MAP_VIZ"
        echo "    * Map Weights: Conf=$QUALITY_MAP_CONF_WEIGHT, Smooth=$QUALITY_MAP_SMOOTH_WEIGHT"
    fi
fi
echo "=================================="
echo ""
echo "Running command:"
echo "$CMD"
echo ""
echo "=================================="

# Execute the command
eval $CMD

echo ""
echo "=================================="
echo "Depth estimation completed!"
echo "Results saved to: $OUTDIR"
echo "=================================="
