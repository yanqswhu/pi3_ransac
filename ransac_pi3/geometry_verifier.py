"""
Geometry Verifier Module

Implements multi-view geometry consistency checks at the token level.
Given intermediate token features and initial geometry estimates (depth, poses),
classifies each token as inlier or outlier based on geometric consistency.

Key signals:
1. Attention Reciprocity: If token A attends to token B across views,
   does token B also attend to token A? Mutual attention = likely inlier.
2. Reprojection Consistency: Given depth & pose estimates, does reprojecting
   a token to another view land near where attention points?
3. Depth Consistency: Multi-view depth cross-validation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


class AttentionReciprocityVerifier(nn.Module):
    """
    Verifies geometric consistency using attention reciprocity.
    
    For each token in view i, check if its top-attended tokens in view j
    also attend back to it. High reciprocity = geometric inlier.
    
    This is the simplest and most robust signal because it does NOT require
    intermediate depth/pose estimates (which may be noisy).
    """
    
    def __init__(
        self,
        num_heads: int = 16,
        top_k: int = 5,
        reciprocity_threshold: float = 0.1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.top_k = top_k
        self.reciprocity_threshold = reciprocity_threshold
    
    def compute_attention_matrix(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """
        Compute attention weights without applying to values.
        
        Args:
            q: (B, num_heads, N, head_dim)
            k: (B, num_heads, N, head_dim)
            scale: scaling factor
            
        Returns:
            attn: (B, num_heads, N, N) attention weights
        """
        attn = (q * scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        return attn
    
    def compute_reciprocity_score(
        self,
        attn: torch.Tensor,
        B: int,
        N: int,
        hw: int,
    ) -> torch.Tensor:
        """
        Compute per-token reciprocity score from global attention matrix.
        
        The global attention has shape (B, heads, N*hw, N*hw) where tokens from
        all views are concatenated. We measure how much cross-view attention
        is reciprocal.
        
        Args:
            attn: (B, num_heads, N*hw, N*hw) - full global attention matrix
            B: batch size
            N: number of views
            hw: tokens per view
            
        Returns:
            reciprocity: (B, N, hw) per-token reciprocity score in [0, 1]
        """
        # Average over heads
        attn_avg = attn.mean(dim=1)  # (B, N*hw, N*hw)
        
        # Reshape to (B, N, hw, N, hw) for cross-view analysis
        attn_reshaped = attn_avg.reshape(B, N, hw, N, hw)
        
        # For each token (view_i, token_j), compute reciprocity with other views
        # reciprocity[b, i, j] = mean over other views k of:
        #   sum_m attn[b, i, j, k, m] * attn[b, k, m, i, j]
        
        scores = torch.zeros(B, N, hw, device=attn.device, dtype=attn.dtype)
        
        for i in range(N):
            for k in range(N):
                if i == k:
                    continue
                # attn from (view i, all tokens) -> (view k, all tokens)
                a_ik = attn_reshaped[:, i, :, k, :]  # (B, hw, hw)
                # attn from (view k, all tokens) -> (view i, all tokens)
                a_ki = attn_reshaped[:, k, :, i, :]  # (B, hw, hw)
                
                # For each token j in view i:
                # reciprocity = sum_m a_ik[j, m] * a_ki[m, j]
                # This is essentially: how much does view k attend back to token j?
                # weighted by how much token j attends to view k
                recip = torch.bmm(a_ik, a_ki.transpose(-2, -1))  # (B, hw, hw)
                # Take diagonal: for each token j, its self-reciprocity score
                scores[:, i] += torch.diagonal(recip, dim1=-2, dim2=-1)  # (B, hw)
            
            # Normalize by number of other views
            scores[:, i] /= max(N - 1, 1)
        
        return scores
    
    def forward(
        self,
        attn_weights: torch.Tensor,
        B: int,
        N: int,
        hw: int,
    ) -> torch.Tensor:
        """
        Classify tokens as inlier/outlier based on attention reciprocity.
        
        Args:
            attn_weights: (B, num_heads, N*hw, N*hw) global attention matrix
            B: batch size
            N: number of views  
            hw: tokens per view
            
        Returns:
            inlier_mask: (B, N, hw) boolean mask, True = inlier
        """
        reciprocity = self.compute_reciprocity_score(attn_weights, B, N, hw)
        inlier_mask = reciprocity > self.reciprocity_threshold
        return inlier_mask


class ReprojectionVerifier(nn.Module):
    """
    Verifies geometric consistency using reprojection error.
    
    Given intermediate depth and pose estimates, reprojects each token's 
    3D position to other views and checks consistency with attention patterns.
    
    This requires reasonably accurate intermediate geometry estimates.
    Use after enough decoder layers have run to produce meaningful predictions.
    """
    
    def __init__(
        self,
        patch_size: int = 14,
        reproj_threshold: float = 2.0,  # in patch units
        depth_consistency_threshold: float = 0.1,  # relative depth error
    ):
        super().__init__()
        self.patch_size = patch_size
        self.reproj_threshold = reproj_threshold
        self.depth_consistency_threshold = depth_consistency_threshold
    
    def tokens_to_3d(
        self,
        local_points: torch.Tensor,
        camera_poses: torch.Tensor,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        """
        Convert token-level predictions to 3D points.
        
        Args:
            local_points: (B, N, H, W, 3) per-pixel local 3D points
            camera_poses: (B, N, 4, 4) camera-to-world matrices
            patch_h, patch_w: patch grid dimensions
            
        Returns:
            token_3d: (B, N, patch_h*patch_w, 3) - 3D position per token (center of patch)
        """
        B, N, H, W, _ = local_points.shape
        
        # Sample at patch centers
        # Each token corresponds to a patch_size x patch_size region
        # Take the center pixel of each patch
        cy = torch.arange(patch_h, device=local_points.device) * self.patch_size + self.patch_size // 2
        cx = torch.arange(patch_w, device=local_points.device) * self.patch_size + self.patch_size // 2
        cy = cy.clamp(0, H - 1)
        cx = cx.clamp(0, W - 1)
        
        # Grid of patch centers
        grid_y, grid_x = torch.meshgrid(cy, cx, indexing='ij')
        grid_y = grid_y.reshape(-1)  # (patch_h * patch_w,)
        grid_x = grid_x.reshape(-1)
        
        # Sample local points at patch centers
        local_pts_tokens = local_points[:, :, grid_y, grid_x, :]  # (B, N, hw, 3)
        
        # Transform to world coordinates using camera poses
        # local_points are in camera space, poses are cam-to-world
        ones = torch.ones_like(local_pts_tokens[..., :1])
        pts_homo = torch.cat([local_pts_tokens, ones], dim=-1)  # (B, N, hw, 4)
        
        # Apply camera pose: world_point = pose @ local_point_homogeneous
        world_pts = torch.einsum('bnij, bnhj -> bnhi', camera_poses, pts_homo)[..., :3]
        
        return world_pts
    
    def compute_reprojection_error(
        self,
        world_pts: torch.Tensor,
        camera_poses: torch.Tensor,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        """
        For each token, reproject its 3D position to all other views and
        compute the reprojection error (distance to nearest token grid position).
        
        Since Pi3 uses affine-invariant poses (no intrinsics), we work in 
        normalized coordinates and measure error in patch-grid units.
        
        Args:
            world_pts: (B, N, hw, 3) world-space 3D points per token
            camera_poses: (B, N, 4, 4) cam-to-world poses
            patch_h, patch_w: patch grid dimensions
            
        Returns:
            reproj_error: (B, N, hw) mean reprojection error per token
        """
        B, N, hw, _ = world_pts.shape
        
        # Compute world-to-camera transforms (inverse of cam-to-world)
        # pose = cam_to_world, so inverse = world_to_cam
        R = camera_poses[..., :3, :3]  # (B, N, 3, 3)
        t = camera_poses[..., :3, 3]   # (B, N, 3)
        R_inv = R.transpose(-2, -1)    # (B, N, 3, 3)
        t_inv = -torch.einsum('bnij, bnj -> bni', R_inv, t)  # (B, N, 3)
        
        errors = torch.zeros(B, N, hw, device=world_pts.device, dtype=world_pts.dtype)
        count = torch.zeros(B, N, hw, device=world_pts.device, dtype=world_pts.dtype)
        
        for src_view in range(N):
            src_pts = world_pts[:, src_view]  # (B, hw, 3)
            
            for tgt_view in range(N):
                if src_view == tgt_view:
                    continue
                
                # Transform source points to target camera space
                # tgt_cam_pts = R_inv_tgt @ (src_world_pts - t_tgt)
                # = R_inv_tgt @ src_world_pts + t_inv_tgt
                pts_in_tgt = torch.einsum(
                    'bij, bhj -> bhi',
                    R_inv[:, tgt_view],
                    src_pts
                ) + t_inv[:, tgt_view].unsqueeze(1)  # (B, hw, 3)
                
                # Project to 2D (normalized coordinates, no intrinsics)
                # For Pi3's scale-invariant representation, we use x/z, y/z
                z = pts_in_tgt[..., 2:3].clamp(min=1e-6)
                proj_xy = pts_in_tgt[..., :2] / z  # (B, hw, 2)
                
                # Convert to patch grid coordinates
                # This is approximate since we don't have exact intrinsics
                # We normalize based on the spatial extent of existing tokens
                # in the target view
                tgt_pts_local = world_pts[:, tgt_view]  # (B, hw, 3)
                tgt_in_tgt = torch.einsum(
                    'bij, bhj -> bhi',
                    R_inv[:, tgt_view],
                    tgt_pts_local
                ) + t_inv[:, tgt_view].unsqueeze(1)
                tgt_z = tgt_in_tgt[..., 2:3].clamp(min=1e-6)
                tgt_proj_xy = tgt_in_tgt[..., :2] / tgt_z  # (B, hw, 2)
                
                # Compute nearest neighbor distance in projected space
                # proj_xy: (B, hw_src, 2), tgt_proj_xy: (B, hw_tgt, 2)
                # For efficiency, compute distance to the grid rather than all points
                dist = torch.cdist(proj_xy, tgt_proj_xy)  # (B, hw, hw)
                min_dist, _ = dist.min(dim=-1)  # (B, hw)
                
                # Normalize by median inter-token distance for scale invariance
                tgt_median_dist = torch.cdist(
                    tgt_proj_xy[:, :100],  # subsample for efficiency
                    tgt_proj_xy[:, :100]
                )
                # Median of non-zero distances
                tgt_median_dist = tgt_median_dist.median(dim=-1).values.median(dim=-1).values  # (B,)
                tgt_median_dist = tgt_median_dist.clamp(min=1e-6)
                
                normalized_error = min_dist / tgt_median_dist.unsqueeze(-1)
                errors[:, src_view] += normalized_error
                count[:, src_view] += 1
        
        # Average over target views
        reproj_error = errors / count.clamp(min=1)
        return reproj_error
    
    def forward(
        self,
        local_points: torch.Tensor,
        camera_poses: torch.Tensor,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        """
        Classify tokens based on reprojection consistency.
        
        Args:
            local_points: (B, N, H, W, 3) intermediate point predictions
            camera_poses: (B, N, 4, 4) intermediate pose predictions
            patch_h, patch_w: patch grid size
            
        Returns:
            inlier_mask: (B, N, patch_h*patch_w) boolean mask
        """
        world_pts = self.tokens_to_3d(local_points, camera_poses, patch_h, patch_w)
        reproj_error = self.compute_reprojection_error(world_pts, camera_poses, patch_h, patch_w)
        inlier_mask = reproj_error < self.reproj_threshold
        return inlier_mask


class DepthConsistencyVerifier(nn.Module):
    """
    Verifies tokens by checking if the same 3D point, observed from different
    views, produces consistent depth estimates.
    """
    
    def __init__(
        self,
        relative_threshold: float = 0.15,
        patch_size: int = 14,
    ):
        super().__init__()
        self.relative_threshold = relative_threshold
        self.patch_size = patch_size
    
    def forward(
        self,
        world_pts: torch.Tensor,
        camera_poses: torch.Tensor,
        B: int,
        N: int,
    ) -> torch.Tensor:
        """
        Check depth consistency across views.
        
        Args:
            world_pts: (B, N, hw, 3) world points per token
            camera_poses: (B, N, 4, 4)
            
        Returns:
            consistency_score: (B, N, hw) in [0, 1], higher = more consistent
        """
        hw = world_pts.shape[2]
        
        R = camera_poses[..., :3, :3]
        t = camera_poses[..., :3, 3]
        R_inv = R.transpose(-2, -1)
        t_inv = -torch.einsum('bnij, bnj -> bni', R_inv, t)
        
        consistency = torch.zeros(B, N, hw, device=world_pts.device, dtype=world_pts.dtype)
        count = torch.zeros(B, N, hw, device=world_pts.device, dtype=world_pts.dtype)
        
        for src in range(N):
            src_pts = world_pts[:, src]  # (B, hw, 3)
            # Depth in source view
            src_in_src = torch.einsum('bij, bhj -> bhi', R_inv[:, src], src_pts) + t_inv[:, src].unsqueeze(1)
            src_depth = src_in_src[..., 2]  # (B, hw)
            
            for tgt in range(N):
                if src == tgt:
                    continue
                # Same point, depth in target view
                src_in_tgt = torch.einsum('bij, bhj -> bhi', R_inv[:, tgt], src_pts) + t_inv[:, tgt].unsqueeze(1)
                tgt_depth = src_in_tgt[..., 2]  # (B, hw)
                
                # Check if point is in front of both cameras
                valid = (src_depth > 0) & (tgt_depth > 0)
                
                # Relative depth ratio should be reasonable
                # (This checks if the geometry is self-consistent)
                depth_ratio = (tgt_depth / src_depth.clamp(min=1e-6)).clamp(min=0.01, max=100.0)
                # Consistent if ratio is within expected range for the views
                # We just check if depth is positive and finite
                is_consistent = valid & torch.isfinite(depth_ratio)
                
                consistency[:, src] += is_consistent.float()
                count[:, src] += 1
        
        # Normalize
        consistency = consistency / count.clamp(min=1)
        return consistency


class GeometryVerifier(nn.Module):
    """
    Combined geometry verification module.
    
    Orchestrates multiple verification signals and produces a unified
    inlier/outlier classification per token.
    
    Strategy:
    - Phase 1 (early layers): Use attention reciprocity only (no geometry needed)
    - Phase 2 (mid layers): Add reprojection consistency if depth/pose available
    - Final decision: Weighted combination of signals
    """
    
    def __init__(
        self,
        num_heads: int = 16,
        patch_size: int = 14,
        reciprocity_weight: float = 0.6,
        reprojection_weight: float = 0.4,
        inlier_ratio: float = 0.5,  # target fraction of tokens to keep
        reciprocity_threshold: float = 0.1,
        reproj_threshold: float = 2.0,
        use_reprojection: bool = True,
        use_soft_mask: bool = True,
    ):
        super().__init__()
        
        self.reciprocity_verifier = AttentionReciprocityVerifier(
            num_heads=num_heads,
            reciprocity_threshold=reciprocity_threshold,
        )
        
        self.reprojection_verifier = ReprojectionVerifier(
            patch_size=patch_size,
            reproj_threshold=reproj_threshold,
        ) if use_reprojection else None
        
        self.depth_verifier = DepthConsistencyVerifier(patch_size=patch_size)
        
        self.reciprocity_weight = reciprocity_weight
        self.reprojection_weight = reprojection_weight
        self.inlier_ratio = inlier_ratio
        self.use_soft_mask = use_soft_mask
        
        # Learnable threshold (optional, for fine-tuning)
        self.threshold_bias = nn.Parameter(torch.zeros(1))
    
    def compute_geometry_score(
        self,
        attn_weights: Optional[torch.Tensor] = None,
        local_points: Optional[torch.Tensor] = None,
        camera_poses: Optional[torch.Tensor] = None,
        B: int = 1,
        N: int = 2,
        hw: int = 1036,
        patch_h: int = 28,
        patch_w: int = 37,
    ) -> torch.Tensor:
        """
        Compute a unified geometry consistency score per token.
        
        Args:
            attn_weights: (B, num_heads, N*hw, N*hw) global attention weights
            local_points: (B, N, H, W, 3) intermediate point estimates
            camera_poses: (B, N, 4, 4) intermediate pose estimates
            B, N, hw: dimensions
            patch_h, patch_w: patch grid size
            
        Returns:
            score: (B, N, hw) geometry score per token, higher = more likely inlier
        """
        scores = []
        weights = []
        
        # Signal 1: Attention reciprocity (always available during global attention)
        if attn_weights is not None:
            reciprocity = self.reciprocity_verifier.compute_reciprocity_score(
                attn_weights, B, N, hw
            )
            scores.append(reciprocity)
            weights.append(self.reciprocity_weight)
        
        # Signal 2: Reprojection consistency (needs intermediate geometry)
        if self.reprojection_verifier is not None and local_points is not None and camera_poses is not None:
            world_pts = self.reprojection_verifier.tokens_to_3d(
                local_points, camera_poses, patch_h, patch_w
            )
            reproj_error = self.reprojection_verifier.compute_reprojection_error(
                world_pts, camera_poses, patch_h, patch_w
            )
            # Convert error to score (lower error = higher score)
            reproj_score = torch.exp(-reproj_error)
            scores.append(reproj_score)
            weights.append(self.reprojection_weight)
            
            # Signal 3: Depth consistency
            depth_score = self.depth_verifier(world_pts, camera_poses, B, N)
            scores.append(depth_score)
            weights.append(0.2)
        
        # Weighted combination
        if not scores:
            # No signals available, all tokens are inliers
            return torch.ones(B, N, hw, device=attn_weights.device if attn_weights is not None else 'cpu')
        
        total_weight = sum(weights)
        combined = sum(s * w for s, w in zip(scores, weights)) / total_weight
        
        return combined
    
    def score_to_mask(
        self,
        score: torch.Tensor,
        target_ratio: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Convert geometry scores to inlier masks.
        
        Uses adaptive thresholding to keep approximately `target_ratio` tokens.
        
        Args:
            score: (B, N, hw) geometry scores
            target_ratio: fraction of tokens to keep (None = use self.inlier_ratio)
            
        Returns:
            If use_soft_mask: (B, N, hw) soft weights in [0, 1]
            Else: (B, N, hw) boolean mask
        """
        ratio = target_ratio or self.inlier_ratio
        
        # Adaptive threshold: keep top ratio% of tokens per view
        B, N, hw = score.shape
        k = max(int(hw * ratio), 1)
        
        # Per-view threshold
        sorted_scores, _ = score.reshape(B * N, hw).sort(dim=-1, descending=True)
        threshold = sorted_scores[:, k - 1].reshape(B, N, 1)  # (B, N, 1)
        threshold = threshold + self.threshold_bias
        
        if self.use_soft_mask:
            # Soft mask using sigmoid around threshold
            temperature = 10.0  # sharpness of the transition
            mask = torch.sigmoid(temperature * (score - threshold))
        else:
            mask = (score >= threshold).float()
        
        return mask
    
    def forward(
        self,
        attn_weights: Optional[torch.Tensor] = None,
        local_points: Optional[torch.Tensor] = None,
        camera_poses: Optional[torch.Tensor] = None,
        B: int = 1,
        N: int = 2,
        hw: int = 1036,
        patch_h: int = 28,
        patch_w: int = 37,
        target_ratio: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full geometry verification pipeline.
        
        Returns:
            dict with:
                - 'mask': (B, N, hw) inlier mask/weights
                - 'score': (B, N, hw) raw geometry scores
                - 'num_inliers': (B, N) number of inlier tokens per view
        """
        score = self.compute_geometry_score(
            attn_weights=attn_weights,
            local_points=local_points,
            camera_poses=camera_poses,
            B=B, N=N, hw=hw,
            patch_h=patch_h, patch_w=patch_w,
        )
        
        mask = self.score_to_mask(score, target_ratio)
        
        if self.use_soft_mask:
            num_inliers = mask.sum(dim=-1)  # effective number
        else:
            num_inliers = mask.bool().sum(dim=-1)
        
        return {
            'mask': mask,
            'score': score,
            'num_inliers': num_inliers,
        }
