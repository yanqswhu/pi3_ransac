"""
RANSAC-Pi3 Experiment Runner

Supports two modes:
1. Full mode (cloud GPU): Run complete model with verification
2. Analysis mode (local GPU): Load saved features, run analysis offline

Usage:
    # Full inference with verification (needs large GPU):
    python -m ransac_pi3.run_experiment --mode full --data_path <path> 
    
    # Offline analysis on saved features (works on 6GB GPU):
    python -m ransac_pi3.run_experiment --mode analysis --features_dir ./extracted_features
    
    # Oracle experiment (needs GT data):
    python -m ransac_pi3.run_experiment --mode oracle --features_dir ./extracted_features --gt_dir <path>
"""

import argparse
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import json
import time

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_full_inference(args):
    """Run full RANSAC-Pi3 inference on images."""
    from pi3.models.pi3 import Pi3
    from pi3.utils.basic import load_images_as_tensor
    from .ransac_pi3_model import RANSACPi3, create_ransac_pi3
    
    print("=" * 60)
    print("RANSAC-Pi3: Full Inference Mode")
    print("=" * 60)
    
    # Create model
    model = create_ransac_pi3(
        checkpoint_path=args.ckpt,
        verification_layer=args.verification_layer,
        inlier_ratio=args.inlier_ratio,
        verification_signals=args.verification_signals,
        mask_mode=args.mask_mode,
    )
    model = model.to(args.device).eval()
    
    # Load images
    imgs = load_images_as_tensor(args.data_path, interval=args.interval)
    if imgs.shape[0] > args.max_frames:
        indices = torch.linspace(0, imgs.shape[0] - 1, args.max_frames).long()
        imgs = imgs[indices]
    
    print(f"Processing {imgs.shape[0]} frames")
    
    # Inference
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=dtype):
            t0 = time.time()
            results = model(imgs[None].to(args.device), return_verification_info=True)
            t1 = time.time()
    
    print(f"\nInference time: {t1 - t0:.2f}s")
    
    # Print verification statistics
    if 'verification_info' in results:
        info = results['verification_info']
        print(f"\nVerification Statistics:")
        print(f"  Layer: {info['verification_layer']}")
        print(f"  Inliers per view: {info['num_inliers'].cpu().numpy()}")
        
        score = info['geometry_score']
        print(f"  Score range: [{score.min().item():.4f}, {score.max().item():.4f}]")
        print(f"  Score mean: {score.mean().item():.4f}")
    
    # Save results
    if args.save_dir:
        save_path = Path(args.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        for key in ['points', 'local_points', 'conf', 'camera_poses']:
            torch.save(results[key].cpu(), save_path / f"result_{key}.pt")
        
        if 'verification_info' in results:
            torch.save(
                {k: v.cpu() if torch.is_tensor(v) else v 
                 for k, v in results['verification_info'].items()},
                save_path / "verification_info.pt"
            )
        
        print(f"\nResults saved to {save_path}")
    
    return results


def run_analysis(args):
    """Run offline analysis on saved features."""
    from .extract_features import load_features
    from .analysis import (
        compute_token_reciprocity_from_saved,
        compute_token_entropy_from_saved,
        compare_selection_strategies,
        analyze_pruning_impact,
        visualize_token_scores,
    )
    
    print("=" * 60)
    print("RANSAC-Pi3: Offline Analysis Mode")
    print("=" * 60)
    
    # Load saved features
    features = load_features(args.features_dir, args.prefix)
    N = features['N']
    H = features['H']
    W = features['W']
    patch_h, patch_w = H // 14, W // 14
    hw_patch = patch_h * patch_w
    
    print(f"Loaded features: {N} views, {H}x{W}, patch grid {patch_h}x{patch_w}")
    print(f"Available layers: {list(features['hidden_states'].keys())}")
    print(f"Attention layers: {list(features['attention_weights'].keys())}")
    
    # Find a global attention layer to analyze
    attn_layers = sorted(features['attention_weights'].keys())
    if not attn_layers:
        print("ERROR: No attention weights saved. Re-run extraction with --save_attention_weights")
        return
    
    # Use the verification layer (or closest available)
    target_layer = args.verification_layer
    analysis_layer = min(attn_layers, key=lambda x: abs(x - target_layer))
    print(f"\nAnalyzing attention at layer {analysis_layer}")
    
    attn = features['attention_weights'][analysis_layer]
    if attn.ndim == 4:
        attn = attn[0]  # Remove batch dim: (heads, N*hw, N*hw)
    
    # 1. Compute reciprocity scores
    print("\n--- Attention Reciprocity Analysis ---")
    reciprocity = compute_token_reciprocity_from_saved(attn, N, patch_start_idx=5)
    print(f"  Score range: [{reciprocity.min():.6f}, {reciprocity.max():.6f}]")
    print(f"  Mean: {reciprocity.mean():.6f}, Std: {reciprocity.std():.6f}")
    
    # Per-view statistics
    for v in range(min(N, 5)):
        view_scores = reciprocity[v]
        print(f"  View {v}: mean={view_scores.mean():.6f}, "
              f"top10%={view_scores.topk(max(hw_patch//10, 1)).values.mean():.6f}, "
              f"bottom10%={view_scores.topk(max(hw_patch//10, 1), largest=False).values.mean():.6f}")
    
    # 2. Compute entropy scores
    print("\n--- Attention Entropy Analysis ---")
    entropy = compute_token_entropy_from_saved(attn, N, patch_start_idx=5)
    print(f"  Entropy range: [{entropy.min():.4f}, {entropy.max():.4f}]")
    print(f"  Mean: {entropy.mean():.4f}")
    
    # 3. Compare selection strategies
    print("\n--- Strategy Comparison ---")
    masks = compare_selection_strategies(attn, N, patch_start_idx=5, ratio=args.inlier_ratio)
    
    print(f"  Keep ratio: {args.inlier_ratio} ({int(hw_patch * args.inlier_ratio)} tokens/view)")
    for name, mask in masks.items():
        # Compute overlap between strategies
        reciprocity_mask = masks.get('reciprocity')
        if reciprocity_mask is not None and name != 'reciprocity':
            overlap = (mask & reciprocity_mask).float().sum() / reciprocity_mask.float().sum()
            print(f"  {name}: overlap with reciprocity = {overlap:.2%}")
    
    # 4. Pruning impact analysis
    print("\n--- Pruning Ratio Analysis ---")
    ratios = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    analysis = analyze_pruning_impact(reciprocity, ratios=ratios)
    
    print(f"  {'Ratio':<8} {'Kept':<8} {'Mean Score (kept)':<20} {'Mean Score (removed)':<20}")
    for i, ratio in enumerate(ratios):
        print(f"  {ratio:<8.1f} {analysis['kept_tokens'][i]:<8} "
              f"{analysis['mean_score_kept'][i]:<20.6f} "
              f"{analysis['mean_score_removed'][i]:<20.6f}")
    
    # 5. Visualizations
    if args.save_dir:
        save_path = Path(args.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save score heatmaps
        for v in range(min(N, 3)):
            visualize_token_scores(
                reciprocity, patch_h, patch_w, view_idx=v,
                save_path=str(save_path / f"reciprocity_view{v}.png")
            )
            visualize_token_scores(
                -entropy, patch_h, patch_w, view_idx=v,  # Negate so high=good
                save_path=str(save_path / f"neg_entropy_view{v}.png")
            )
        
        # Save numerical results
        results = {
            'reciprocity_stats': {
                'mean': reciprocity.mean().item(),
                'std': reciprocity.std().item(),
                'min': reciprocity.min().item(),
                'max': reciprocity.max().item(),
            },
            'entropy_stats': {
                'mean': entropy.mean().item(),
                'std': entropy.std().item(),
            },
            'pruning_analysis': analysis,
            'config': {
                'analysis_layer': analysis_layer,
                'N': N,
                'H': H, 'W': W,
                'patch_h': patch_h, 'patch_w': patch_w,
                'inlier_ratio': args.inlier_ratio,
            }
        }
        
        with open(save_path / "analysis_results.json", 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save raw scores
        torch.save(reciprocity, save_path / "reciprocity_scores.pt")
        torch.save(entropy, save_path / "entropy_scores.pt")
        
        print(f"\nResults saved to {save_path}")


def run_oracle(args):
    """Run oracle experiment with ground truth geometry."""
    from .extract_features import load_features
    from .analysis import (
        oracle_geometry_verification,
        compute_token_reciprocity_from_saved,
        analyze_pruning_impact,
    )
    
    print("=" * 60)
    print("RANSAC-Pi3: Oracle Experiment")
    print("=" * 60)
    
    # Load features
    features = load_features(args.features_dir, args.prefix)
    N = features['N']
    H = features['H']
    W = features['W']
    patch_h, patch_w = H // 14, W // 14
    
    # Load ground truth
    gt_dir = Path(args.gt_dir)
    gt_depth = torch.load(gt_dir / "depth.pt", map_location='cpu')  # (N, H, W)
    gt_poses = torch.load(gt_dir / "poses.pt", map_location='cpu')  # (N, 4, 4)
    gt_intrinsics = torch.load(gt_dir / "intrinsics.pt", map_location='cpu')  # (N, 3, 3)
    
    print(f"Ground truth loaded: {N} views, depth range [{gt_depth.min():.2f}, {gt_depth.max():.2f}]")
    
    # Oracle verification
    print("\n--- Oracle Geometry Verification ---")
    oracle_mask = oracle_geometry_verification(
        gt_depth, gt_poses, gt_intrinsics,
        patch_size=14,
        reproj_threshold=args.reproj_threshold,
    )
    
    oracle_ratio = oracle_mask.float().mean().item()
    print(f"  Oracle inlier ratio: {oracle_ratio:.2%}")
    for v in range(min(N, 5)):
        v_ratio = oracle_mask[v].float().mean().item()
        print(f"  View {v}: {v_ratio:.2%} inliers")
    
    # Compare with our method (reciprocity)
    attn_layers = sorted(features.get('attention_weights', {}).keys())
    if attn_layers:
        analysis_layer = min(attn_layers, key=lambda x: abs(x - args.verification_layer))
        attn = features['attention_weights'][analysis_layer]
        if attn.ndim == 4:
            attn = attn[0]
        
        reciprocity = compute_token_reciprocity_from_saved(attn, N, patch_start_idx=5)
        
        # How well does reciprocity correlate with oracle?
        hw_patch = patch_h * patch_w
        
        # For each view, compute precision/recall at different thresholds
        print("\n--- Reciprocity vs Oracle Comparison ---")
        for ratio in [0.3, 0.5, 0.7]:
            k = max(int(hw_patch * ratio), 1)
            _, indices = reciprocity.sort(dim=-1, descending=True)
            pred_mask = torch.zeros_like(oracle_mask)
            for v in range(N):
                pred_mask[v, indices[v, :k]] = True
            
            # Precision: of predicted inliers, how many are true inliers?
            precision = (pred_mask & oracle_mask).float().sum() / pred_mask.float().sum().clamp(min=1)
            # Recall: of true inliers, how many did we keep?
            recall = (pred_mask & oracle_mask).float().sum() / oracle_mask.float().sum().clamp(min=1)
            f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-6)
            
            print(f"  Ratio={ratio:.1f}: Precision={precision:.3f}, "
                  f"Recall={recall:.3f}, F1={f1:.3f}")
    
    # Save oracle results
    if args.save_dir:
        save_path = Path(args.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        torch.save(oracle_mask, save_path / "oracle_inlier_mask.pt")
        print(f"\nOracle mask saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='RANSAC-Pi3 Experiment Runner')
    
    # Mode
    parser.add_argument('--mode', type=str, required=True,
                       choices=['full', 'analysis', 'oracle'],
                       help='Experiment mode')
    
    # Data
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to images (full mode)')
    parser.add_argument('--features_dir', type=str, default='./extracted_features',
                       help='Directory with saved features (analysis/oracle mode)')
    parser.add_argument('--gt_dir', type=str, default=None,
                       help='Directory with GT depth/poses (oracle mode)')
    parser.add_argument('--prefix', type=str, default='scene',
                       help='Feature file prefix')
    
    # Model config
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--verification_layer', type=int, default=13,
                       help='Decoder layer for verification (should be odd=global)')
    parser.add_argument('--inlier_ratio', type=float, default=0.5)
    parser.add_argument('--verification_signals', type=str, default='reciprocity',
                       choices=['reciprocity', 'reprojection', 'all'])
    parser.add_argument('--mask_mode', type=str, default='soft',
                       choices=['soft', 'hard'])
    parser.add_argument('--reproj_threshold', type=float, default=5.0)
    
    # General
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--max_frames', type=int, default=10)
    parser.add_argument('--interval', type=int, default=1)
    parser.add_argument('--save_dir', type=str, default='./results')
    
    args = parser.parse_args()
    
    if args.mode == 'full':
        if args.data_path is None:
            parser.error("--data_path required for full mode")
        run_full_inference(args)
    elif args.mode == 'analysis':
        run_analysis(args)
    elif args.mode == 'oracle':
        if args.gt_dir is None:
            parser.error("--gt_dir required for oracle mode")
        run_oracle(args)


if __name__ == '__main__':
    main()
