"""
RANSAC-Pi3 Model

A modified Pi3 model that inserts geometry-verified token selection between 
decoder layers. The pipeline:

1. Encode images with DINOv2 (unchanged)
2. Run first L_coarse decoder layers (build initial cross-view associations)
3. Geometry verification: classify tokens as inlier/outlier
4. Run remaining decoder layers with masked/weighted global attention
5. Decode outputs (points, confidence, camera poses)

For dense output recovery, outlier token positions are filled via:
- Interpolation from neighboring inlier tokens (for depth/points)
- Low-confidence marking (for downstream awareness)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
from copy import deepcopy

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pi3.models.pi3 import Pi3
from pi3.utils.geometry import homogenize_points
from .geometry_verifier import GeometryVerifier


class MaskedGlobalAttention(nn.Module):
    """
    Wrapper that applies a token mask to global attention.
    
    In global attention layers (odd-indexed), tokens are reshaped to (B, N*hw, dim).
    We apply the inlier mask to weight or skip outlier tokens.
    
    Two modes:
    - 'soft': Multiply token contributions by mask weights (differentiable)
    - 'hard': Use attention_mask to zero out outlier tokens (more efficient)
    """
    
    def __init__(self, mode: str = 'soft'):
        super().__init__()
        self.mode = mode
    
    def apply_mask_to_hidden(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor,
        B: int,
        N: int,
        hw: int,
    ) -> torch.Tensor:
        """
        Apply inlier mask to hidden states before global attention.
        
        Args:
            hidden: (B, N*hw, dim) - global attention input
            mask: (B, N, hw) - inlier weights [0, 1]
            B, N, hw: dimensions
            
        Returns:
            masked_hidden: (B, N*hw, dim) with outlier tokens downweighted
        """
        if self.mode == 'soft':
            # Reshape mask to match hidden
            mask_flat = mask.reshape(B, N * hw, 1)  # (B, N*hw, 1)
            # Scale token representations by their inlier weight
            # This means outlier tokens contribute less to attention
            return hidden * mask_flat
        else:
            # Hard mask: zero out outlier tokens entirely
            mask_flat = (mask > 0.5).float().reshape(B, N * hw, 1)
            return hidden * mask_flat
    
    def create_attention_mask(
        self,
        mask: torch.Tensor,
        B: int,
        N: int,
        hw: int,
    ) -> Optional[torch.Tensor]:
        """
        Create an attention mask that prevents attending to outlier tokens.
        
        Args:
            mask: (B, N, hw) inlier weights
            B, N, hw: dimensions
            
        Returns:
            attn_mask: (B, 1, N*hw, N*hw) or None
            Mask values: 0 for allowed, -inf for blocked
        """
        if self.mode == 'soft':
            return None  # Soft mode doesn't use attention mask
        
        # Hard mode: block attention TO outlier tokens (but allow FROM them)
        mask_flat = (mask > 0.5).reshape(B, N * hw)  # (B, N*hw)
        
        # Key mask: which keys can be attended to
        # Shape: (B, 1, 1, N*hw) - broadcast over queries and heads
        attn_mask = torch.zeros(B, 1, 1, N * hw, device=mask.device, dtype=mask.dtype)
        attn_mask[~mask_flat.unsqueeze(1).unsqueeze(1).bool().expand_as(attn_mask)] = float('-inf')
        
        return attn_mask


class DenseOutputRecovery(nn.Module):
    """
    Recovers dense outputs for masked (outlier) token positions.
    
    Three strategies:
    1. Spatial interpolation from neighboring inlier tokens
    2. Feature propagation: use inlier features to predict outlier outputs
    3. Pass-through with low confidence (simplest)
    """
    
    def __init__(
        self,
        strategy: str = 'interpolation',
        patch_h: int = 28,
        patch_w: int = 37,
    ):
        super().__init__()
        self.strategy = strategy
        self.patch_h = patch_h
        self.patch_w = patch_w
    
    def interpolate_2d(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        patch_h: int,
        patch_w: int,
    ) -> torch.Tensor:
        """
        Fill masked positions by interpolating from unmasked neighbors.
        
        Args:
            values: (B*N, hw, dim) token features
            mask: (B*N, hw) binary mask (1=inlier, has value; 0=needs filling)
            patch_h, patch_w: spatial grid dimensions
            
        Returns:
            filled: (B*N, hw, dim) with outlier positions interpolated
        """
        BN, hw, dim = values.shape
        
        # Reshape to 2D grid
        values_2d = values.reshape(BN, patch_h, patch_w, dim).permute(0, 3, 1, 2)  # (BN, dim, H, W)
        mask_2d = mask.reshape(BN, 1, patch_h, patch_w).float()  # (BN, 1, H, W)
        
        # Weighted interpolation: convolve values and mask separately
        # Then divide to get normalized interpolation
        kernel_size = 3
        padding = kernel_size // 2
        
        # Apply mask to values (zero out outliers)
        masked_values = values_2d * mask_2d  # (BN, dim, H, W)
        
        # Average pooling with mask normalization
        # This effectively interpolates from neighbors
        weight = torch.ones(1, 1, kernel_size, kernel_size, device=values.device) / (kernel_size ** 2)
        
        # Process each channel (or batch them)
        filled = masked_values.clone()
        mask_sum = F.conv2d(mask_2d, weight, padding=padding)
        mask_sum = mask_sum.clamp(min=1e-6)
        
        for _ in range(3):  # Iterative filling for large gaps
            value_sum = F.conv2d(filled * mask_2d, weight.expand(dim, 1, -1, -1), 
                                padding=padding, groups=dim)
            new_values = value_sum / mask_sum
            # Only fill positions that are outliers
            outlier_mask = (1 - mask_2d).bool().expand_as(filled)
            filled[outlier_mask] = new_values[outlier_mask]
            # Update effective mask (now everything is filled)
            mask_2d = torch.ones_like(mask_2d)
        
        # Reshape back
        filled = filled.permute(0, 2, 3, 1).reshape(BN, hw, dim)
        return filled
    
    def forward(
        self,
        hidden: torch.Tensor,
        inlier_mask: torch.Tensor,
        B: int,
        N: int,
        hw: int,
    ) -> torch.Tensor:
        """
        Recover dense features for all token positions.
        
        Args:
            hidden: (B*N, hw, dim) features (outlier positions may be degraded)
            inlier_mask: (B, N, hw) mask
            
        Returns:
            recovered: (B*N, hw, dim) with all positions having valid features
        """
        if self.strategy == 'passthrough':
            return hidden
        
        mask_flat = inlier_mask.reshape(B * N, hw)
        
        if self.strategy == 'interpolation':
            return self.interpolate_2d(hidden, mask_flat, self.patch_h, self.patch_w)
        
        return hidden


class RANSACPi3(nn.Module):
    """
    RANSAC-Pi3: Pi3 with geometry-verified token selection.
    
    Key parameters:
        - verification_layer: which decoder layer to insert verification after
            (default: 12, roughly 1/3 into the 36-layer decoder)
        - inlier_ratio: target fraction of tokens to keep (default: 0.5)
        - verification_signals: which signals to use ('reciprocity', 'reprojection', 'all')
        - mask_mode: 'soft' (differentiable) or 'hard' (efficient)
        - recovery_strategy: how to handle outlier positions in dense output
    """
    
    def __init__(
        self,
        base_model: Optional[Pi3] = None,
        verification_layer: int = 12,
        inlier_ratio: float = 0.5,
        verification_signals: str = 'reciprocity',  # 'reciprocity', 'reprojection', 'all'
        mask_mode: str = 'soft',
        recovery_strategy: str = 'interpolation',
        patch_size: int = 14,
    ):
        super().__init__()
        
        # Use provided model or create new one
        if base_model is not None:
            self.base = base_model
        else:
            self.base = Pi3()
        
        self.verification_layer = verification_layer
        self.inlier_ratio = inlier_ratio
        self.patch_size = patch_size
        
        # Geometry verifier
        use_reproj = verification_signals in ('reprojection', 'all')
        self.geometry_verifier = GeometryVerifier(
            num_heads=16,  # Pi3 uses 16 heads
            patch_size=patch_size,
            inlier_ratio=inlier_ratio,
            use_reprojection=use_reproj,
            use_soft_mask=(mask_mode == 'soft'),
        )
        
        # Masked attention handler
        self.masked_attention = MaskedGlobalAttention(mode=mask_mode)
        
        # Dense output recovery
        self.recovery = DenseOutputRecovery(strategy=recovery_strategy)
        
        # For extracting intermediate geometry (lightweight decoder heads)
        # We can use a subset of the full decoder heads for efficiency
        self.has_intermediate_heads = (verification_signals in ('reprojection', 'all'))
        
        if self.has_intermediate_heads:
            # Lightweight intermediate heads (smaller than full heads)
            dec_embed_dim = self.base.dec_embed_dim
            self.intermediate_point_proj = nn.Linear(dec_embed_dim, 3)
            self.intermediate_pose_proj = nn.Sequential(
                nn.Linear(dec_embed_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 12),  # 3x3 rotation + 3 translation
            )
    
    def extract_intermediate_geometry(
        self,
        hidden: torch.Tensor,
        B: int,
        N: int,
        hw: int,
        H: int,
        W: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Extract rough geometry estimates from intermediate features.
        
        Args:
            hidden: (B*N, hw, dim) token features at verification layer
            
        Returns:
            local_points: (B, N, H, W, 3) or None
            camera_poses: (B, N, 4, 4) or None
        """
        if not self.has_intermediate_heads:
            return None, None
        
        patch_h = H // self.patch_size
        patch_w = W // self.patch_size
        
        # Skip register tokens
        patch_hidden = hidden[:, self.base.patch_start_idx:]  # (B*N, patch_hw, dim)
        
        # Rough 3D points (per-token, not per-pixel)
        pts_tokens = self.intermediate_point_proj(patch_hidden)  # (B*N, patch_hw, 3)
        
        # Upsample to full resolution
        pts_2d = pts_tokens.reshape(B * N, patch_h, patch_w, 3).permute(0, 3, 1, 2)
        pts_full = F.interpolate(pts_2d, size=(H, W), mode='bilinear', align_corners=False)
        local_points = pts_full.permute(0, 2, 3, 1).reshape(B, N, H, W, 3)
        
        # Rough camera poses from token average
        pose_feat = hidden.mean(dim=1)  # (B*N, dim)
        pose_raw = self.intermediate_pose_proj(pose_feat)  # (B*N, 12)
        pose_raw = pose_raw.reshape(B * N, 3, 4)
        
        # SVD orthogonalize rotation
        R = pose_raw[:, :, :3]
        t = pose_raw[:, :, 3]
        U, S, Vh = torch.linalg.svd(R)
        R_ortho = U @ Vh
        # Ensure proper rotation (det = 1)
        det = torch.det(R_ortho)
        Vh[:, -1] *= det.unsqueeze(-1).sign()
        R_ortho = U @ Vh
        
        poses = torch.eye(4, device=hidden.device, dtype=hidden.dtype).unsqueeze(0).expand(B * N, -1, -1).clone()
        poses[:, :3, :3] = R_ortho
        poses[:, :3, 3] = t
        camera_poses = poses.reshape(B, N, 4, 4)
        
        return local_points, camera_poses
    
    def extract_attention_weights(
        self,
        block,
        hidden: torch.Tensor,
        xpos: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract attention weights from a global attention layer without
        modifying the hidden states.
        
        Args:
            block: decoder block (BlockRope)
            hidden: (B, N*hw, dim) input to global attention
            xpos: positional encoding
            
        Returns:
            attn_weights: (B, num_heads, N*hw, N*hw)
        """
        # Replicate the attention computation but return weights
        x_norm = block.norm1(hidden)
        attn_module = block.attn
        
        B, Nhw, C = x_norm.shape
        num_heads = attn_module.num_heads
        head_dim = C // num_heads
        
        qkv = attn_module.qkv(x_norm).reshape(B, Nhw, 3, num_heads, head_dim).transpose(1, 3)
        q, k, v = [qkv[:, :, i] for i in range(3)]
        q, k = attn_module.q_norm(q).to(v.dtype), attn_module.k_norm(k).to(v.dtype)
        
        if attn_module.rope is not None:
            q = attn_module.rope(q, xpos)
            k = attn_module.rope(k, xpos)
        
        # Compute attention weights
        scale = head_dim ** -0.5
        attn_weights = (q * scale) @ k.transpose(-2, -1)
        attn_weights = attn_weights.softmax(dim=-1)
        
        return attn_weights
    
    def decode_with_verification(
        self,
        hidden: torch.Tensor,
        N: int,
        H: int,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Modified decode that inserts geometry verification.
        
        Returns:
            final_hidden: concatenated features for downstream heads
            pos: positional encoding
            verification_info: dict with verification metadata
        """
        BN, hw_enc, _ = hidden.shape
        patch_h = H // self.patch_size
        patch_w = W // self.patch_size
        B = BN // N
        
        hidden = hidden.reshape(B * N, hw_enc, -1)
        
        # Add register tokens
        register_token = self.base.register_token.repeat(B, N, 1, 1).reshape(
            B * N, *self.base.register_token.shape[-2:]
        )
        hidden = torch.cat([register_token, hidden], dim=1)
        hw = hidden.shape[1]  # includes register tokens
        
        # Position encoding
        if self.base.pos_type.startswith('rope'):
            pos = self.base.position_getter(B * N, patch_h, patch_w, hidden.device)
        
        if self.base.patch_start_idx > 0:
            pos = pos + 1
            pos_special = torch.zeros(B * N, self.base.patch_start_idx, 2).to(hidden.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)
        
        # Verification state
        inlier_mask = None
        verification_info = {}
        
        final_output = []
        
        for i in range(len(self.base.decoder)):
            blk = self.base.decoder[i]
            
            if i % 2 == 0:
                # Frame attention: (B*N, hw, dim)
                pos_local = pos.reshape(B * N, hw, -1)
                hidden = hidden.reshape(B * N, hw, -1)
            else:
                # Global attention: (B, N*hw, dim)
                pos_local = pos.reshape(B, N * hw, -1)
                hidden = hidden.reshape(B, N * hw, -1)
            
            # === GEOMETRY VERIFICATION POINT ===
            if i == self.verification_layer and i % 2 == 1:
                # We're at a global attention layer — perfect for verification
                # Extract attention weights for reciprocity analysis
                attn_weights = self.extract_attention_weights(blk, hidden, pos_local)
                
                # Optionally get intermediate geometry
                hidden_for_geom = hidden.reshape(B * N, hw, -1)
                local_points, camera_poses = self.extract_intermediate_geometry(
                    hidden_for_geom, B, N, hw, H, W
                )
                
                # Run geometry verification
                hw_patch = hw - self.base.patch_start_idx  # exclude register tokens
                verify_result = self.geometry_verifier(
                    attn_weights=attn_weights,
                    local_points=local_points,
                    camera_poses=camera_poses,
                    B=B, N=N, hw=hw_patch,
                    patch_h=patch_h, patch_w=patch_w,
                    target_ratio=self.inlier_ratio,
                )
                
                # Expand mask to include register tokens (always keep them)
                register_mask = torch.ones(B, N, self.base.patch_start_idx, 
                                          device=hidden.device, dtype=verify_result['mask'].dtype)
                inlier_mask = torch.cat([register_mask, verify_result['mask']], dim=-1)  # (B, N, hw)
                
                verification_info = {
                    'geometry_score': verify_result['score'],
                    'inlier_mask': verify_result['mask'],
                    'num_inliers': verify_result['num_inliers'],
                    'verification_layer': i,
                }
            
            # Apply mask to global attention layers after verification
            if inlier_mask is not None and i > self.verification_layer and i % 2 == 1:
                # Downweight outlier tokens in global attention
                hidden = self.masked_attention.apply_mask_to_hidden(
                    hidden, inlier_mask, B, N, hw
                )
            
            # Run the block
            hidden = blk(hidden, xpos=pos_local)
            
            # Collect final outputs
            if i + 1 in [len(self.base.decoder) - 1, len(self.base.decoder)]:
                final_output.append(hidden.reshape(B * N, hw, -1))
        
        # Recovery: restore outlier token features before output heads
        if inlier_mask is not None and self.recovery.strategy != 'passthrough':
            for idx in range(len(final_output)):
                final_output[idx] = self.recovery(
                    final_output[idx], inlier_mask, B, N, hw
                )
        
        combined = torch.cat([final_output[0], final_output[1]], dim=-1)
        pos_out = pos.reshape(B * N, hw, -1)
        
        return combined, pos_out, verification_info
    
    def forward(
        self,
        imgs: torch.Tensor,
        return_verification_info: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with geometry-verified token selection.
        
        Args:
            imgs: (B, N, 3, H, W) input images, pixel values in [0, 1]
            return_verification_info: if True, include verification metadata
            
        Returns:
            dict with standard Pi3 outputs + optional verification info
        """
        imgs = (imgs - self.base.image_mean) / self.base.image_std
        
        B, N, _, H, W = imgs.shape
        patch_h, patch_w = H // 14, W // 14
        
        # Encode with DINOv2 (unchanged)
        imgs_flat = imgs.reshape(B * N, _, H, W)
        hidden = self.base.encoder(imgs_flat, is_training=True)
        
        if isinstance(hidden, dict):
            hidden = hidden["x_norm_patchtokens"]
        
        # Modified decode with verification
        hidden, pos, verification_info = self.decode_with_verification(hidden, N, H, W)
        
        # Output heads (same as base Pi3)
        point_hidden = self.base.point_decoder(hidden, xpos=pos)
        conf_hidden = self.base.conf_decoder(hidden, xpos=pos)
        camera_hidden = self.base.camera_decoder(hidden, xpos=pos)
        
        with torch.amp.autocast(device_type='cuda', enabled=False):
            # Local points
            point_hidden = point_hidden.float()
            ret = self.base.point_head(
                [point_hidden[:, self.base.patch_start_idx:]], (H, W)
            ).reshape(B, N, H, W, -1)
            xy, z = ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points = torch.cat([xy * z, z], dim=-1)
            
            # Confidence
            conf_hidden = conf_hidden.float()
            conf = self.base.conf_head(
                [conf_hidden[:, self.base.patch_start_idx:]], (H, W)
            ).reshape(B, N, H, W, -1)
            
            # Modify confidence for outlier regions
            if 'inlier_mask' in verification_info:
                # Mark outlier token regions with lower confidence
                outlier_mask = (1 - verification_info['inlier_mask'])  # (B, N, hw_patch)
                outlier_2d = outlier_mask.reshape(B * N, 1, patch_h, patch_w)
                outlier_full = F.interpolate(
                    outlier_2d, size=(H, W), mode='nearest'
                ).reshape(B, N, H, W, 1)
                # Reduce confidence in outlier regions
                conf = conf - 2.0 * outlier_full  # shift logits down
            
            # Camera poses
            camera_hidden = camera_hidden.float()
            camera_poses = self.base.camera_head(
                camera_hidden[:, self.base.patch_start_idx:], patch_h, patch_w
            ).reshape(B, N, 4, 4)
            
            # Unproject to world coordinates
            points = torch.einsum(
                'bnij, bnhwj -> bnhwi',
                camera_poses,
                homogenize_points(local_points)
            )[..., :3]
        
        result = dict(
            points=points,
            local_points=local_points,
            conf=conf,
            camera_poses=camera_poses,
        )
        
        if return_verification_info:
            result['verification_info'] = verification_info
        
        return result


def create_ransac_pi3(
    checkpoint_path: Optional[str] = None,
    verification_layer: int = 12,
    inlier_ratio: float = 0.5,
    verification_signals: str = 'reciprocity',
    mask_mode: str = 'soft',
    **kwargs,
) -> RANSACPi3:
    """
    Factory function to create a RANSAC-Pi3 model.
    
    Args:
        checkpoint_path: path to Pi3 pretrained weights (or None for random init)
        verification_layer: decoder layer index to insert verification
        inlier_ratio: fraction of tokens to keep
        verification_signals: 'reciprocity', 'reprojection', or 'all'
        mask_mode: 'soft' or 'hard'
        
    Returns:
        RANSACPi3 model
    """
    # Load base Pi3
    if checkpoint_path is not None:
        base = Pi3()
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        if 'model' in state_dict:
            state_dict = state_dict['model']
        base.load_state_dict(state_dict, strict=False)
    else:
        # Try loading from HuggingFace
        try:
            base = Pi3.from_pretrained("yyfz233/Pi3")
        except Exception:
            base = Pi3()
    
    model = RANSACPi3(
        base_model=base,
        verification_layer=verification_layer,
        inlier_ratio=inlier_ratio,
        verification_signals=verification_signals,
        mask_mode=mask_mode,
        **kwargs,
    )
    
    return model
