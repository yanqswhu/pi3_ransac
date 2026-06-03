"""
Analysis & Visualization Tools for RANSAC-Pi3

These tools are designed to run OFFLINE on saved intermediate features,
so you can do the core algorithmic development on a 6GB GPU without
needing to run the full Pi3 model.

Workflow:
1. On a cloud GPU: Run `extract_features.py` to save intermediate tensors
2. On local GPU: Load saved tensors and run analysis/visualization here
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path


def compute_token_reciprocity_from_saved(
    attn_weights: torch.Tensor,
    N: int,
    patch_start_idx: int = 5,
) -> torch.Tensor:
    """
    Compute attention reciprocity scores from saved attention weights.
    
    This is the core analysis that can run on CPU or a small GPU
    using pre-saved attention matrices.
    
    Args:
        attn_weights: (num_heads, N*hw, N*hw) saved global attention weights
        N: number of views
        patch_start_idx: number of register/special tokens to skip
        
    Returns:
        reciprocity: (N, hw_patch) per-token reciprocity score
    """
    # Average over heads
    attn_avg = attn_weights.mean(dim=0)  # (N*hw, N*hw)
    
    hw = attn_avg.shape[0] // N
    hw_patch = hw - patch_start_idx
    
    # Only analyze patch tokens (skip register tokens)
    # Reshape to view structure
    attn_reshaped = attn_avg.reshape(N, hw, N, hw)
    # Focus on patch tokens
    attn_patch = attn_reshaped[:, patch_start_idx:, :, patch_start_idx:]  # (N, hw_patch, N, hw_patch)
    
    scores = torch.zeros(N, hw_patch)
    
    for i in range(N):
        for k in range(N):
            if i == k:
                continue
            # Forward attention: view i -> view k
            a_ik = attn_patch[i, :, k, :]  # (hw_patch, hw_patch)
            # Backward attention: view k -> view i  
            a_ki = attn_patch[k, :, i, :]  # (hw_patch, hw_patch)
            
            # Reciprocity: for token j in view i,
            # how much does its attention to view k get reciprocated?
            recip = (a_ik * a_ki.T).sum(dim=-1)  # (hw_patch,)
            scores[i] += recip
        
        scores[i] /= max(N - 1, 1)
    
    return scores


def compute_token_entropy_from_saved(
    attn_weights: torch.Tensor,
    N: int,
    patch_start_idx: int = 5,
) -> torch.Tensor:
    """
    Compute per-token attention entropy (cross-view only).
    
    Low entropy = token has focused cross-view attention = likely geometric inlier
    High entropy = diffuse attention = possibly sky/flat region/outlier
    
    Args:
        attn_weights: (num_heads, N*hw, N*hw) 
        N: number of views
        
    Returns:
        entropy: (N, hw_patch) per-token cross-view attention entropy
    """
    attn_avg = attn_weights.mean(dim=0)  # (N*hw, N*hw)
    hw = attn_avg.shape[0] // N
    hw_patch = hw - patch_start_idx
    
    attn_reshaped = attn_avg.reshape(N, hw, N, hw)
    
    entropy = torch.zeros(N, hw_patch)
    
    for i in range(N):
        # Cross-view attention from view i to all other views
        cross_attn = []
        for k in range(N):
            if i == k:
                continue
            cross_attn.append(attn_reshaped[i, patch_start_idx:, k, patch_start_idx:])
        
        # Stack and normalize
        cross_attn = torch.stack(cross_attn, dim=1)  # (hw_patch, N-1, hw_patch)
        cross_attn = cross_attn.reshape(hw_patch, -1)  # (hw_patch, (N-1)*hw_patch)
        
        # Normalize to distribution
        cross_attn = cross_attn / cross_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        
        # Compute entropy
        log_attn = torch.log(cross_attn + 1e-8)
        entropy[i] = -(cross_attn * log_attn).sum(dim=-1)
    
    return entropy


def oracle_geometry_verification(
    gt_depth: torch.Tensor,
    gt_poses: torch.Tensor,
    gt_intrinsics: torch.Tensor,
    patch_size: int = 14,
    reproj_threshold: float = 5.0,  # pixels
) -> torch.Tensor:
    """
    Oracle experiment: use ground truth geometry to classify tokens.
    
    This establishes the UPPER BOUND of what geometry-based token
    selection can achieve.
    
    Args:
        gt_depth: (N, H, W) ground truth depth maps
        gt_poses: (N, 4, 4) ground truth camera-to-world poses
        gt_intrinsics: (N, 3, 3) camera intrinsics
        patch_size: token patch size
        reproj_threshold: reprojection error threshold in pixels
        
    Returns:
        inlier_mask: (N, patch_h*patch_w) boolean mask
    """
    N, H, W = gt_depth.shape
    patch_h, patch_w = H // patch_size, W // patch_size
    hw = patch_h * patch_w
    
    # Token center coordinates
    cy = torch.arange(patch_h) * patch_size + patch_size // 2
    cx = torch.arange(patch_w) * patch_size + patch_size // 2
    grid_y, grid_x = torch.meshgrid(cy, cx, indexing='ij')
    grid_y = grid_y.reshape(-1).float()
    grid_x = grid_x.reshape(-1).float()
    
    # Sample depth at token centers
    token_depth = gt_depth[:, grid_y.long(), grid_x.long()]  # (N, hw)
    
    # Unproject to 3D for each view
    K_inv = torch.linalg.inv(gt_intrinsics)  # (N, 3, 3)
    
    # Pixel coords (homogeneous)
    pts_2d = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1)  # (hw, 3)
    pts_2d = pts_2d.unsqueeze(0).expand(N, -1, -1)  # (N, hw, 3)
    
    # Camera coordinates
    pts_cam = torch.einsum('nij, nhj -> nhi', K_inv, pts_2d) * token_depth.unsqueeze(-1)  # (N, hw, 3)
    
    # World coordinates
    ones = torch.ones(*pts_cam.shape[:-1], 1)
    pts_homo = torch.cat([pts_cam, ones], dim=-1)  # (N, hw, 4)
    pts_world = torch.einsum('nij, nhj -> nhi', gt_poses, pts_homo)[..., :3]  # (N, hw, 3)
    
    # For each token, reproject to other views and check error
    inlier_mask = torch.zeros(N, hw, dtype=torch.bool)
    
    # World-to-camera transforms
    R = gt_poses[:, :3, :3]
    t = gt_poses[:, :3, 3]
    R_inv = R.transpose(-2, -1)
    t_inv = -torch.einsum('nij, nj -> ni', R_inv, t)
    
    for src in range(N):
        errors = []
        for tgt in range(N):
            if src == tgt:
                continue
            
            # Project source world points to target camera
            pts_tgt_cam = torch.einsum('ij, hj -> hi', R_inv[tgt], pts_world[src]) + t_inv[tgt]
            
            # Project to pixels
            z = pts_tgt_cam[:, 2:3].clamp(min=1e-6)
            pts_tgt_norm = pts_tgt_cam / z  # (hw, 3)
            pts_tgt_px = torch.einsum('ij, hj -> hi', gt_intrinsics[tgt], pts_tgt_norm)[:, :2]
            
            # Check if in image bounds
            in_bounds = (
                (pts_tgt_px[:, 0] >= 0) & (pts_tgt_px[:, 0] < W) &
                (pts_tgt_px[:, 1] >= 0) & (pts_tgt_px[:, 1] < H) &
                (pts_tgt_cam[:, 2] > 0)
            )
            
            # Depth consistency check
            tgt_pixel_x = pts_tgt_px[:, 0].long().clamp(0, W - 1)
            tgt_pixel_y = pts_tgt_px[:, 1].long().clamp(0, H - 1)
            tgt_depth_at_proj = gt_depth[tgt, tgt_pixel_y, tgt_pixel_x]
            projected_depth = pts_tgt_cam[:, 2]
            
            depth_consistent = (
                (tgt_depth_at_proj > 0) &
                ((projected_depth - tgt_depth_at_proj).abs() / tgt_depth_at_proj.clamp(min=1e-6) < 0.1)
            )
            
            errors.append(in_bounds & depth_consistent)
        
        if errors:
            # Token is inlier if consistent in at least one other view
            consistent_count = torch.stack(errors, dim=0).float().sum(dim=0)
            inlier_mask[src] = consistent_count >= 1
    
    return inlier_mask


def visualize_token_scores(
    scores: torch.Tensor,
    patch_h: int,
    patch_w: int,
    view_idx: int = 0,
    save_path: Optional[str] = None,
) -> np.ndarray:
    """
    Visualize token geometry scores as a heatmap.
    
    Args:
        scores: (N, hw_patch) per-token scores
        patch_h, patch_w: grid dimensions
        view_idx: which view to visualize
        save_path: if provided, save figure to this path
        
    Returns:
        heatmap: (patch_h, patch_w) numpy array
    """
    heatmap = scores[view_idx].reshape(patch_h, patch_w).numpy()
    
    if save_path:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            im = ax.imshow(heatmap, cmap='RdYlGn', vmin=0)
            ax.set_title(f'Token Geometry Score (View {view_idx})')
            plt.colorbar(im)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        except ImportError:
            print("matplotlib not available, skipping visualization")
    
    return heatmap


def analyze_pruning_impact(
    scores: torch.Tensor,
    gt_points: Optional[torch.Tensor] = None,
    ratios: List[float] = [0.3, 0.5, 0.7, 0.9],
) -> Dict[str, List[float]]:
    """
    Analyze the impact of different pruning ratios on token selection.
    
    Args:
        scores: (N, hw_patch) geometry scores
        gt_points: optional (N, hw_patch, 3) ground truth 3D positions
        ratios: list of keep ratios to evaluate
        
    Returns:
        analysis: dict with statistics per ratio
    """
    N, hw = scores.shape
    results = {
        'ratios': ratios,
        'kept_tokens': [],
        'mean_score_kept': [],
        'mean_score_removed': [],
    }
    
    if gt_points is not None:
        results['reconstruction_coverage'] = []
    
    for ratio in ratios:
        k = max(int(hw * ratio), 1)
        
        # Top-k selection per view
        _, indices = scores.sort(dim=-1, descending=True)
        kept_idx = indices[:, :k]
        removed_idx = indices[:, k:]
        
        # Statistics
        results['kept_tokens'].append(k)
        
        kept_scores = torch.gather(scores, 1, kept_idx)
        results['mean_score_kept'].append(kept_scores.mean().item())
        
        if removed_idx.shape[1] > 0:
            removed_scores = torch.gather(scores, 1, removed_idx)
            results['mean_score_removed'].append(removed_scores.mean().item())
        else:
            results['mean_score_removed'].append(0.0)
        
        if gt_points is not None:
            # How much of the scene is still covered?
            kept_pts = torch.gather(
                gt_points, 1,
                kept_idx.unsqueeze(-1).expand(-1, -1, 3)
            )
            # Simple coverage metric: volume of convex hull approximation
            spatial_range = kept_pts.max(dim=1).values - kept_pts.min(dim=1).values
            full_range = gt_points.max(dim=1).values - gt_points.min(dim=1).values
            coverage = (spatial_range / full_range.clamp(min=1e-6)).mean().item()
            results['reconstruction_coverage'].append(coverage)
    
    return results


def compare_selection_strategies(
    attn_weights: torch.Tensor,
    N: int,
    patch_start_idx: int = 5,
    ratio: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    Compare different token selection strategies:
    1. Geometry (reciprocity) - our method
    2. Similarity (FastVGGT-style) - baseline
    3. Random - lower bound
    4. Attention magnitude - another baseline
    
    Args:
        attn_weights: (num_heads, N*hw, N*hw)
        N: number of views
        ratio: keep ratio
        
    Returns:
        masks: dict of {strategy_name: (N, hw_patch) boolean mask}
    """
    hw = attn_weights.shape[1] // N
    hw_patch = hw - patch_start_idx
    k = max(int(hw_patch * ratio), 1)
    
    masks = {}
    
    # 1. Our method: reciprocity
    reciprocity = compute_token_reciprocity_from_saved(attn_weights, N, patch_start_idx)
    _, recip_idx = reciprocity.sort(dim=-1, descending=True)
    recip_mask = torch.zeros(N, hw_patch, dtype=torch.bool)
    for v in range(N):
        recip_mask[v, recip_idx[v, :k]] = True
    masks['reciprocity'] = recip_mask
    
    # 2. Entropy-based (low entropy = focused attention = keep)
    entropy = compute_token_entropy_from_saved(attn_weights, N, patch_start_idx)
    _, entropy_idx = entropy.sort(dim=-1, descending=False)  # ascending: low entropy first
    entropy_mask = torch.zeros(N, hw_patch, dtype=torch.bool)
    for v in range(N):
        entropy_mask[v, entropy_idx[v, :k]] = True
    masks['low_entropy'] = entropy_mask
    
    # 3. Attention magnitude (how much total attention a token receives)
    attn_avg = attn_weights.mean(dim=0)  # (N*hw, N*hw)
    attn_received = attn_avg.sum(dim=0).reshape(N, hw)[:, patch_start_idx:]  # (N, hw_patch)
    _, mag_idx = attn_received.sort(dim=-1, descending=True)
    mag_mask = torch.zeros(N, hw_patch, dtype=torch.bool)
    for v in range(N):
        mag_mask[v, mag_idx[v, :k]] = True
    masks['attn_magnitude'] = mag_mask
    
    # 4. Random baseline
    random_mask = torch.zeros(N, hw_patch, dtype=torch.bool)
    for v in range(N):
        perm = torch.randperm(hw_patch)[:k]
        random_mask[v, perm] = True
    masks['random'] = random_mask
    
    # 5. Uniform spatial sampling (structured baseline)
    uniform_mask = torch.zeros(N, hw_patch, dtype=torch.bool)
    step = max(hw_patch // k, 1)
    uniform_indices = torch.arange(0, hw_patch, step)[:k]
    for v in range(N):
        uniform_mask[v, uniform_indices] = True
    masks['uniform_spatial'] = uniform_mask
    
    return masks
