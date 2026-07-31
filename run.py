import argparse
import cv2
import glob
import matplotlib
import numpy as np
import os
import random
import sys
import torch
import albumentations as A

from Depth_LM.dpt import DepthAnythingV2

# Import quality metrics from quality_metrics_dev directory
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'quality_metrics_dev'))
from depth_quality_metrics import (
    compute_confidence_maps,
    compute_depth_smoothness,
    compute_edge_aware_smoothness,
    compute_combined_quality_score,
    save_quality_scores,
    compute_quality_map,
    save_quality_map,
    save_quality_summary_csv
)


def create_fundus_background_mask(image, threshold=10):
    """
    Create a binary mask to identify background (black) regions in fundus images.
    
    Args:
        image: BGR fundus image
        threshold: intensity threshold to separate background from fundus (default=10)
    Returns:
        Binary mask where True = valid fundus region, False = background
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Threshold to create initial mask (background is dark)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    
    # Morphological operations to clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Find largest contour (main fundus region)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
    
    # Return as boolean mask
    return mask > 0


def detect_optic_disc_center(image, method='brightness'):
    """
    Detect the approximate center of the optic disc in fundus image.
    For fundus images, we typically use the image center or brightest region.
    
    Args:
        image: BGR fundus image
        method: 'center' uses image center, 'brightness' uses brightest region
    Returns:
        (center_x, center_y) tuple
    """
    h, w = image.shape[:2]
    
    if method == 'center':
        # Use image center
        return (w // 2, h // 2)
    elif method == 'brightness':
        # Find brightest region (likely optic disc)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Apply Gaussian blur to reduce noise
        gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)
        # Find maximum brightness location
        _, _, _, max_loc = cv2.minMaxLoc(gray_blur)
        return max_loc
    else:
        return (w // 2, h // 2)


def cartesian_to_polar(image, center=None, max_radius=None, center_method='center'):
    """
    Convert fundus image from Cartesian to polar coordinates.
    Similar to CE-Net's polar transformation for OD/OC segmentation.
    
    Args:
        image: Input BGR image
        center: (x, y) tuple for transformation center. If None, auto-detect
        max_radius: Maximum radius for polar transform. If None, use image diagonal/2
        center_method: Method for center detection ('center' or 'brightness')
    Returns:
        polar_image: Transformed image in polar coordinates
        transform_info: Dictionary containing center and max_radius for inverse transform
    """
    h, w = image.shape[:2]
    
    # Detect center if not provided
    if center is None:
        center = detect_optic_disc_center(image, method=center_method)
    
    # Calculate max radius if not provided
    if max_radius is None:
        max_radius = int(np.sqrt((w/2)**2 + (h/2)**2))
    
    # Polar transformation using linearPolar
    # Output size: height=max_radius, width=360 (or similar angular resolution)
    polar_image = cv2.linearPolar(image, center, max_radius, 
                                   cv2.WARP_FILL_OUTLIERS + cv2.INTER_LINEAR)
    
    transform_info = {
        'center': center,
        'max_radius': max_radius,
        'original_shape': (h, w)
    }
    
    return polar_image, transform_info


def polar_to_cartesian(polar_image, transform_info):
    """
    Convert image from polar back to Cartesian coordinates.
    
    Args:
        polar_image: Image in polar coordinates
        transform_info: Dictionary with center, max_radius, and original_shape
    Returns:
        cartesian_image: Transformed back to Cartesian coordinates
    """
    center = transform_info['center']
    max_radius = transform_info['max_radius']
    original_shape = transform_info['original_shape']
    
    # Inverse polar transformation
    cartesian_image = cv2.linearPolar(polar_image, center, max_radius,
                                      cv2.WARP_FILL_OUTLIERS + cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    
    # Ensure output matches original shape
    if cartesian_image.shape[:2] != original_shape:
        cartesian_image = cv2.resize(cartesian_image, (original_shape[1], original_shape[0]))
    
    return cartesian_image


def main():

    parser = argparse.ArgumentParser(description='Depth Anything V2')
    
    #parser.add_argument('--img-path', type=str)
    #parser.add_argument('--input-size', type=int, default=518)
    #parser.add_argument('--outdir', type=str, default='./vis_depth')

    #### ORIGA

    # multi-view
    parser.add_argument('--img-path', type=str, default =r'/home/featurize/data/ORIGA/process_in_node2/ROI_region_200/650image')
    parser.add_argument('--input-size', type=int, default=256)
    parser.add_argument('--outdir', type=str, default=r'/home/featurize/data/ORIGA/process_in_node2/ROI_region_200/Depth_prediction_all_V2/Augmentation_test')


    parser.add_argument('--encoder', type=str, default='vitb', choices=['vits', 'vitb', 'vitl', 'vitg'])
    
    parser.add_argument('--pred-only', dest='pred_only', action='store_true', help='only display the prediction')
    parser.add_argument('--grayscale', dest='grayscale', action='store_true', help='do not apply colorful palette')
    
    # Ensemble arguments
    parser.add_argument('--num-augmentations', type=int, default=5, help='number of augmented versions for ensemble (1=no ensemble)')
    parser.add_argument('--ensemble-method', type=str, default='mean', choices=['mean', 'median'], help='ensemble method for combining depth maps')
    
    # Polar transformation arguments
    parser.add_argument('--use-polar', action='store_true', help='include polar transformation as a separate branch in ensemble')
    parser.add_argument('--polar-center-method', type=str, default='center', choices=['center', 'brightness'], 
                        help='method to detect polar transformation center')
    
    # Background masking arguments
    parser.add_argument('--mask-background', action='store_true', help='set background regions to depth 0 using fundus mask')
    parser.add_argument('--bg-threshold', type=int, default=10, help='threshold for background detection (default=10)')
    
    # Quality assessment arguments
    parser.add_argument('--compute-quality', action='store_true', help='compute quality scores for each prediction')
    parser.add_argument('--use-edge-aware', action='store_true', help='use edge-aware smoothness (considers image edges)')
    parser.add_argument('--quality-alpha', type=float, default=1.0, help='confidence sensitivity parameter (default=1.0)')
    parser.add_argument('--quality-beta', type=float, default=15.0, help='smoothness sensitivity parameter (default=15.0 for edge-aware, 10.0 for standard)')
    parser.add_argument('--edge-threshold', type=float, default=0.1, help='edge detection threshold for edge-aware smoothness (default=0.1)')
    parser.add_argument('--confidence-weight', type=float, default=0.6, help='weight for confidence score (default=0.6)')
    parser.add_argument('--smoothness-weight', type=float, default=0.4, help='weight for smoothness score (default=0.4)')
    parser.add_argument('--save-quality-viz', action='store_true', help='save confidence map visualizations (deprecated, use --save-sub-quality-maps)')
    parser.add_argument('--save-sub-quality-maps', action='store_true', help='save confidence and smoothness map visualizations (sub-components of quality map)')
    parser.add_argument('--save-quality-summary', action='store_true', help='save quality scores to CSV summary file (quality_summary.csv)')
    
    # Pixel-level quality map arguments
    parser.add_argument('--compute-quality-map', action='store_true', help='compute pixel-level quality map (requires --compute-quality)')
    parser.add_argument('--quality-map-conf-weight', type=float, default=0.9, help='weight for confidence in quality map (default=0.9)')
    parser.add_argument('--quality-map-smooth-weight', type=float, default=0.1, help='weight for smoothness in quality map (default=0.1)')
    parser.add_argument('--save-quality-map-viz', action='store_true', help='save quality map visualizations')
    
    # Random seed for reproducibility
    parser.add_argument('--seed', type=int, default=14, help='random seed for reproducibility (default=14)')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to: {args.seed}")
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    
    depth_anything = DepthAnythingV2(**model_configs[args.encoder])
    # Use absolute path to checkpoint
    checkpoint_path = os.path.join(os.path.dirname(__file__), 'checkpoints', f'depth_anything_v2_{args.encoder}.pth')
    depth_anything.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    depth_anything = depth_anything.to(DEVICE).eval()
    
    # Create augmentation pipeline for ensemble
    # CRITICAL: seed parameter ensures reproducibility across runs
    augment = A.Compose([
        A.GaussNoise(std_range=(0.05, 0.12), p=0.7),  # Increased: 5-12% noise
        A.GaussianBlur(blur_limit=(3, 7), p=0.6),     # Increased blur range
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),  # Increased: ±20%
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=20, val_shift_limit=20, p=0.4),  # Color variations
        A.MultiplicativeNoise(multiplier=(0.85, 1.15), elementwise=True, p=0.4),  # Multiplicative noise
        A.ISONoise(color_shift=(0.01, 0.08), intensity=(0.1, 0.5), p=0.3),  # Camera sensor noise
    ], seed=args.seed)
    
    if os.path.isfile(args.img_path):
        if args.img_path.endswith('txt'):
            with open(args.img_path, 'r') as f:
                filenames = f.read().splitlines()
        else:
            filenames = [args.img_path]
    else:
        filenames = glob.glob(os.path.join(args.img_path, '**/*'), recursive=True)
    
    # Output directory naming: ens{total}_raw{raw}_aug{aug}_pol{pol}_{method}
    # Format: vitb_ens3_raw1_aug1_pol1_mean (shows total ensemble maps and breakdown)
    # Example: num_augmentations=2, use_polar=true → ens3_raw1_aug1_pol1 (1 raw + 1 aug + 1 polar = 3 total)
    total_branches = args.num_augmentations + (1 if args.use_polar else 0)
    raw_count = 1  # Always 1 original image
    aug_count = args.num_augmentations - 1  # Number of augmented versions
    pol_count = 1 if args.use_polar else 0  # 1 if polar enabled, 0 otherwise
    ensemble_suffix = f"_ens{total_branches}_raw{raw_count}_aug{aug_count}_pol{pol_count}_{args.ensemble_method}"
    mask_suffix = "_masked" if args.mask_background else ""
    outdir_with_model_name = os.path.join(args.outdir, r"Depth_Anything_V2", args.encoder + ensemble_suffix + mask_suffix)
    os.makedirs(outdir_with_model_name, exist_ok=True)
    
    print(f"\n Output directory: {outdir_with_model_name}")
    print(f" Configuration:")
    print(f"   - Pixel augmentations: {args.num_augmentations} (original + {args.num_augmentations - 1} augmented)")
    print(f"   - Polar transformation: {'ENABLED' if args.use_polar else 'DISABLED'}")
    print(f"   - Total depth maps: {total_branches} (pixel aug{' + polar' if args.use_polar else ''})")
    print(f"   - Ensemble method: {args.ensemble_method}")
    print(f"   - Quality assessment: {'ENABLED' if args.compute_quality else 'DISABLED'}")
    print()
    
    #cmap = matplotlib.colormaps.get_cmap('Spectral_r') ##bug version not the newest
    cmap = matplotlib.cm.get_cmap('Spectral_r')
    
    for k, filename in enumerate(filenames):
        print(f'Progress {k+1}/{len(filenames)}: {filename}')
        
        raw_image = cv2.imread(filename)
        
        # Create ensemble with configurable polar transformation
        # Total depth maps = 1 (original) + (num_augmentations - 1) (augmented) + [0 or 1 (polar)]
        depth_maps = []
        
        total_branches = args.num_augmentations + (1 if args.use_polar else 0)
        polar_status = 'with polar' if args.use_polar else 'without polar'
        print(f'  Processing ensemble: {args.num_augmentations} branches (original + {args.num_augmentations - 1} augmented) {polar_status} = {total_branches} total')
        
        # 1. Original image (ALWAYS included)
        depth = depth_anything.infer_image(raw_image, args.input_size)
        depth_maps.append(depth)
        print(f'    Original depth map computed')
        
        # 2. Pixel-level augmented versions (configurable: 0 to N)
        if args.num_augmentations > 1:
            num_augmented = args.num_augmentations - 1
            print(f'    Computing {num_augmented} augmented versions...')
            for i in range(num_augmented):
                augmented = augment(image=raw_image)['image']
                depth_aug = depth_anything.infer_image(augmented, args.input_size)
                depth_maps.append(depth_aug)
            print(f'    {num_augmented} augmented depth maps computed')
        
        # 3. Polar transformation branch (OPTIONAL - controlled by --use-polar flag)
        if args.use_polar:
            print(f'    Processing polar transformation (center: {args.polar_center_method})...')
            
            # Convert to polar coordinates
            polar_image, transform_info = cartesian_to_polar(
                raw_image, 
                center=None,  # Auto-detect
                max_radius=None,
                center_method=args.polar_center_method
            )
            
            # Depth estimation on polar image
            depth_polar = depth_anything.infer_image(polar_image, args.input_size)
            
            # Inverse transform: convert depth map back to Cartesian
            # Resize depth_polar to match polar_image dimensions for proper inverse transform
            depth_polar_resized = cv2.resize(depth_polar, 
                                            (polar_image.shape[1], polar_image.shape[0]),
                                            interpolation=cv2.INTER_LINEAR)
            
            # Convert single-channel depth to 3-channel for linearPolar (it expects multi-channel)
            depth_polar_3ch = np.stack([depth_polar_resized]*3, axis=-1)
            depth_cartesian_3ch = polar_to_cartesian(depth_polar_3ch, transform_info)
            depth_cartesian = depth_cartesian_3ch[:, :, 0]  # Take one channel
            
            # Resize to match other depth maps
            if depth_cartesian.shape != depth_maps[0].shape:
                depth_cartesian = cv2.resize(depth_cartesian, 
                                            (depth_maps[0].shape[1], depth_maps[0].shape[0]),
                                            interpolation=cv2.INTER_LINEAR)
            
            depth_maps.append(depth_cartesian)
            print(f' ✓ Polar depth map computed and added')
        
        # Ensemble all branches
        depth_maps_stacked = np.stack(depth_maps, axis=0)
        if args.ensemble_method == 'mean':
            depth = np.mean(depth_maps_stacked, axis=0)
        else:  # median
            depth = np.median(depth_maps_stacked, axis=0)
        
        print(f'  Final ensemble from {len(depth_maps)} depth maps (method={args.ensemble_method})')
        
        # Compute quality scores if enabled
        quality_result = None
        if args.compute_quality:
            print(f'  Computing quality assessment...')
            
            # Compute confidence from ensemble
            # Check if we have enough depth maps for confidence calculation
            if len(depth_maps) < 2:
                print(f'    Only {len(depth_maps)} depth map available, setting confidence to 0')
                confidence_score = 0.0
                mean_depth = depth_maps[0]  # Use the single depth map as mean
                confidence_map = np.zeros_like(mean_depth, dtype=np.float32)
                confidence_result = {
                    'confidence_map': confidence_map,
                    'quality_score': confidence_score,
                    'mean_depth': mean_depth
                }
            else:
                confidence_result = compute_confidence_maps(
                    depth_maps,
                    alpha=args.quality_alpha,
                    return_variance=False
                )
                confidence_score = confidence_result['quality_score']
                mean_depth = confidence_result['mean_depth']
            
            confidence_map = confidence_result['confidence_map']
            
            # Determine if we need smoothness maps for quality map computation
            return_smoothness_map = args.compute_quality_map
            
            # Compute smoothness (edge-aware or standard)
            if args.use_edge_aware:
                # Use edge-aware smoothness with original image
                smoothness_result = compute_edge_aware_smoothness(
                    mean_depth,
                    image=raw_image,  # Pass original RGB image
                    beta=args.quality_beta,
                    edge_threshold=args.edge_threshold,
                    return_details=False,
                    return_map=return_smoothness_map
                )
                smoothness_type = 'edge-aware'
            else:
                # Standard total variation smoothness
                smoothness_result = compute_depth_smoothness(
                    mean_depth,
                    beta=args.quality_beta,
                    return_tv=False,
                    return_map=return_smoothness_map
                )
                smoothness_type = 'standard'
            
            smoothness_score = smoothness_result['quality_score']
            smoothness_map = smoothness_result.get('smoothness_map', None)
            
            # Combine scores (sample-level)
            combined_score = (args.confidence_weight * confidence_score + 
                              args.smoothness_weight * smoothness_score)
            
            # Compute quality map (pixel-level) if requested
            quality_map_result = None
            if args.compute_quality_map and smoothness_map is not None:
                quality_map_result = compute_quality_map(
                    confidence_map,
                    smoothness_map,
                    confidence_weight=args.quality_map_conf_weight,
                    smoothness_weight=args.quality_map_smooth_weight
                )
                print(f'    Quality map computed (mean={quality_map_result["mean_quality"]:.4f})')
            
            # Store in result dict
            quality_result = {
                'combined_score': combined_score,
                'confidence_score': confidence_score,
                'smoothness_score': smoothness_score,
                'confidence_map': confidence_map,
                'smoothness_map': smoothness_map,
                'quality_map': quality_map_result['quality_map'] if quality_map_result else None,
                'mean_depth': mean_depth
            }
            
            print(f'    Quality scores:')
            print(f'      - Combined: {combined_score:.4f}')
            print(f'      - Confidence: {confidence_score:.4f}')
            print(f'      - Smoothness ({smoothness_type}): {smoothness_score:.4f}')
        
        # Post-processing: Apply background masking if enabled
        if args.mask_background:
            print(f'  Applying background masking...')
            # Create fundus mask from raw image
            fundus_mask = create_fundus_background_mask(raw_image, threshold=args.bg_threshold)
            
            # Resize mask to match depth map dimensions
            mask_resized = cv2.resize(fundus_mask.astype(np.uint8), 
                                     (depth.shape[1], depth.shape[0]), 
                                     interpolation=cv2.INTER_NEAREST).astype(bool)
            
            # Set background regions to 0 in depth map
            depth[~mask_resized] = 0
            print(f'  Background regions masked (set to depth 0)')
        
        depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
        depth = depth.astype(np.uint8)
        
        # if args.grayscale:
        #     depth_gray = np.repeat(depth[..., np.newaxis], 3, axis=-1)
        # else:
        #     depth_color = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)


        depth_gray = np.repeat(depth[..., np.newaxis], 3, axis=-1)
        depth_color = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)
        
        if args.pred_only:
            cv2.imwrite(os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '.png'), depth)
        else:
            ### middle with white region
            split_region = np.ones((raw_image.shape[0], 3, 3), dtype=np.uint8) * 255
            combined_result = cv2.hconcat([raw_image, split_region, depth_color])
            ### remove middle white region
            #combined_result = cv2.hconcat([raw_image, depth])
        
            #cv2.imwrite(os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '_gray.png'), depth_gray) ## gray
            #cv2.imwrite(os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '_color.png'), depth_color) ## color
            #cv2.imwrite(os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '_combined.png'), combined_result) ## show

            cv2.imwrite(os.path.join(outdir_with_model_name, os.path.splitext(os.path.basename(filename))[0] + '_gray.png'), depth_gray) ## gray
            cv2.imwrite(os.path.join(outdir_with_model_name, os.path.splitext(os.path.basename(filename))[0] + '_color.png'), depth_color) ## color
            cv2.imwrite(os.path.join(outdir_with_model_name, os.path.splitext(os.path.basename(filename))[0] + '_combined.png'), combined_result) ## show
        
        # Save quality assessment results if computed
        if quality_result is not None:
            base_name = os.path.splitext(os.path.basename(filename))[0]
            
            # Save quality scores to text file
            quality_txt_path = os.path.join(outdir_with_model_name, base_name + '_quality.txt')
            save_quality_scores(
                quality_txt_path,
                quality_result,
                os.path.basename(filename),
                len(depth_maps),
                args.quality_alpha,
                args.quality_beta,
                args.confidence_weight,
                args.smoothness_weight
            )
            print(f'    Quality report saved: {base_name}_quality.txt')
            
            # Save sub-quality maps (confidence and smoothness) if requested
            if args.save_sub_quality_maps or args.save_quality_viz:
                # Save confidence map
                confidence_map = quality_result['confidence_map']
                conf_map_path = os.path.join(outdir_with_model_name, base_name + '_confidence_map.png')
                save_quality_map(conf_map_path, confidence_map, colormap='jet')
                print(f'    Confidence map saved: {base_name}_confidence_map.png')
                
                # Save confidence map as NPY
                conf_map_npy_path = os.path.join(outdir_with_model_name, base_name + '_confidence_map.npy')
                np.save(conf_map_npy_path, confidence_map)
                print(f'    Confidence map array saved: {base_name}_confidence_map.npy')
                
                # Save smoothness map if available
                if quality_result['smoothness_map'] is not None:
                    smoothness_map = quality_result['smoothness_map']
                    smooth_map_path = os.path.join(outdir_with_model_name, base_name + '_smoothness_map.png')
                    save_quality_map(smooth_map_path, smoothness_map, colormap='jet')
                    print(f'    Smoothness map saved: {base_name}_smoothness_map.png')
                    
                    # Save smoothness map as NPY
                    smooth_map_npy_path = os.path.join(outdir_with_model_name, base_name + '_smoothness_map.npy')
                    np.save(smooth_map_npy_path, smoothness_map)
                    print(f'    Smoothness map array saved: {base_name}_smoothness_map.npy')
            
            # Save quality map visualization if requested
            if args.save_quality_map_viz and quality_result['quality_map'] is not None:
                quality_map_path = os.path.join(outdir_with_model_name, base_name + '_quality_map.png')
                save_quality_map(quality_map_path, quality_result['quality_map'], colormap='jet')
                print(f'    Quality map saved: {base_name}_quality_map.png')
                
                # Optionally save as numpy array for later use
                quality_map_npy_path = os.path.join(outdir_with_model_name, base_name + '_quality_map.npy')
                np.save(quality_map_npy_path, quality_result['quality_map'])
                print(f'    Quality map array saved: {base_name}_quality_map.npy')
            
            # Save to CSV summary if requested
            if args.save_quality_summary:
                csv_path = os.path.join(outdir_with_model_name, 'quality_summary.csv')
                save_quality_summary_csv(
                    csv_path,
                    os.path.basename(filename),
                    quality_result,
                    total_branches,
                    args.quality_alpha,
                    args.quality_beta,
                    args.confidence_weight,
                    args.smoothness_weight,
                    args.quality_map_conf_weight if args.compute_quality_map else None,
                    args.quality_map_smooth_weight if args.compute_quality_map else None
                )




if __name__ == '__main__':
    main()

###
# 1. Polar Transformation Functions
# detect_optic_disc_center(): Automatically detects center point (image center or brightest region)
# cartesian_to_polar(): Converts fundus image to polar coordinates
# polar_to_cartesian(): Inverse transformation for depth maps
####
# 2. Separate Branch Architecture
# ***Standard augmentation branch (UNCHANGED): Your existing augmentations (noise, blur, rotation, brightness/contrast)
# ***Polar transformation branch (NEW): Completely separate branch that:
#  1. Transforms raw image to polar coordinates
#  2. Runs depth estimation on polar image
#  3. Inverse-transforms depth prediction back to Cartesian
#  4. Adds to ensemble pool

##4. How It Works:
# Standard augmentations run as before (num_augmentations branches)
# Polar branch processes separately:
# Raw image → Polar transform → Depth estimation → Inverse polar → Cartesian depth
# All depth maps ensembled together (mean or median)
# Output naming includes "_polar" suffix to distinguish results

####========= useage examples:=========###

# # Polar branch only (with original image)
# python run.py --use-polar --num-augmentations 1
            
# # Polar branch + 5 standard augmentations (total 6 branches)
# python run.py --use-polar --num-augmentations 5
            
            
