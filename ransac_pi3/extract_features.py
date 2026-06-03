"""
Feature Extraction Script

Run this on a cloud GPU (e.g., AutoDL A100) to extract and save 
intermediate features from Pi3. These saved features can then be 
analyzed locally on a 6GB GPU.

Usage:
    python -m ransac_pi3.extract_features \
        --data_path <path/to/images> \
        --save_dir <output/directory> \
        --layers_to_save 11 12 13 23 35 \
        --save_attention_weights
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pi3.models.pi3 import Pi3
from pi3.utils.basic import load_images_as_tensor


class Pi3FeatureExtractor:
    """
    Wraps Pi3 model to extract and save intermediate features.
    
    Hooks into decoder layers to capture:
    - Hidden states at specified layers
    - Attention weights at global attention layers
    - Final outputs (points, poses, confidence)
    """
    
    def __init__(
        self,
        model: Pi3,
        layers_to_save: List[int] = [11, 12, 13, 23, 35],
        save_attention: bool = True,
    ):
        self.model = model
        self.layers_to_save = layers_to_save
        self.save_attention = save_attention
        
        # Storage for hooked features
        self.saved_hidden = {}
        self.saved_attention = {}
        self.hooks = []
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward hooks on decoder layers."""
        
        for layer_idx in self.layers_to_save:
            if layer_idx >= len(self.model.decoder):
                continue
            
            block = self.model.decoder[layer_idx]
            
            # Hook to save hidden states
            def make_hidden_hook(idx):
                def hook(module, input, output):
                    self.saved_hidden[idx] = output.detach().cpu()
                return hook
            
            h = block.register_forward_hook(make_hidden_hook(layer_idx))
            self.hooks.append(h)
            
            # Hook to save attention weights (only for global layers = odd indices)
            if self.save_attention and layer_idx % 2 == 1:
                attn_module = block.attn
                
                def make_attn_hook(idx):
                    def hook(module, input, output):
                        # We need to recompute attention weights here
                        # since FlashAttention doesn't expose them
                        # Store input instead for later computation
                        self.saved_attention[f"layer_{idx}_input"] = input[0].detach().cpu()
                    return hook
                
                # Hook on the norm1 output (attention input)
                def make_norm_hook(idx):
                    def hook(module, input, output):
                        self.saved_attention[f"layer_{idx}_normed"] = output.detach().cpu()
                    return hook
                
                h = block.norm1.register_forward_hook(make_norm_hook(layer_idx))
                self.hooks.append(h)
    
    def extract_attention_weights(
        self,
        layer_idx: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """
        Compute attention weights from saved normalized inputs.
        
        NOTE: This is expensive for large sequences. Only do for small N.
        """
        key = f"layer_{layer_idx}_normed"
        if key not in self.saved_attention:
            return None
        
        x_normed = self.saved_attention[key].to(device)
        block = self.model.decoder[layer_idx]
        attn_module = block.attn
        
        B, Nhw, C = x_normed.shape
        num_heads = attn_module.num_heads
        head_dim = C // num_heads
        
        with torch.no_grad():
            qkv = attn_module.qkv(x_normed).reshape(B, Nhw, 3, num_heads, head_dim).transpose(1, 3)
            q, k, v = [qkv[:, :, i] for i in range(3)]
            q, k = attn_module.q_norm(q).to(v.dtype), attn_module.k_norm(k).to(v.dtype)
            
            # Note: We skip RoPE here for simplicity in analysis
            # The relative patterns should still be informative
            
            scale = head_dim ** -0.5
            # Compute in chunks to save memory
            chunk_size = 256
            attn_weights = torch.zeros(B, num_heads, Nhw, Nhw, device=device)
            
            for start in range(0, Nhw, chunk_size):
                end = min(start + chunk_size, Nhw)
                q_chunk = q[:, :, start:end]  # (B, heads, chunk, head_dim)
                attn_chunk = (q_chunk * scale) @ k.transpose(-2, -1)  # (B, heads, chunk, Nhw)
                attn_chunk = attn_chunk.softmax(dim=-1)
                attn_weights[:, :, start:end] = attn_chunk
        
        return attn_weights.cpu()
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks = []
    
    def clear(self):
        """Clear saved features."""
        self.saved_hidden = {}
        self.saved_attention = {}
    
    @torch.no_grad()
    def extract(
        self,
        imgs: torch.Tensor,
        compute_attention: bool = True,
    ) -> dict:
        """
        Run forward pass and collect all intermediate features.
        
        Args:
            imgs: (B, N, 3, H, W) or (N, 3, H, W) images in [0, 1]
            compute_attention: whether to compute full attention matrices
            
        Returns:
            dict with saved features and model outputs
        """
        self.clear()
        
        if imgs.ndim == 4:
            imgs = imgs.unsqueeze(0)  # Add batch dim
        
        device = next(self.model.parameters()).device
        dtype = torch.float16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        
        with torch.amp.autocast('cuda', dtype=dtype):
            outputs = self.model(imgs.to(device))
        
        result = {
            'hidden_states': dict(self.saved_hidden),
            'outputs': {k: v.cpu() for k, v in outputs.items()},
            'N': imgs.shape[1],
            'H': imgs.shape[3],
            'W': imgs.shape[4],
        }
        
        # Compute attention weights for global layers
        if compute_attention:
            attn_weights = {}
            for layer_idx in self.layers_to_save:
                if layer_idx % 2 == 1:  # Global attention layers
                    try:
                        w = self.extract_attention_weights(layer_idx, device)
                        if w is not None:
                            attn_weights[layer_idx] = w
                    except RuntimeError as e:
                        print(f"Warning: Could not extract attention at layer {layer_idx}: {e}")
            result['attention_weights'] = attn_weights
        
        return result


def save_features(features: dict, save_dir: str, prefix: str = "scene"):
    """Save extracted features to disk."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Save hidden states
    for layer_idx, hidden in features['hidden_states'].items():
        torch.save(hidden, save_path / f"{prefix}_hidden_layer{layer_idx}.pt")
    
    # Save attention weights
    if 'attention_weights' in features:
        for layer_idx, attn in features['attention_weights'].items():
            torch.save(attn, save_path / f"{prefix}_attn_layer{layer_idx}.pt")
    
    # Save outputs
    for key, val in features['outputs'].items():
        torch.save(val, save_path / f"{prefix}_output_{key}.pt")
    
    # Save metadata
    meta = {
        'N': features['N'],
        'H': features['H'],
        'W': features['W'],
        'layers_saved': list(features['hidden_states'].keys()),
    }
    torch.save(meta, save_path / f"{prefix}_metadata.pt")
    
    print(f"Saved features to {save_path}")
    print(f"  Hidden states: {len(features['hidden_states'])} layers")
    if 'attention_weights' in features:
        print(f"  Attention weights: {len(features['attention_weights'])} layers")
    print(f"  Outputs: {list(features['outputs'].keys())}")


def load_features(save_dir: str, prefix: str = "scene") -> dict:
    """Load previously saved features."""
    save_path = Path(save_dir)
    
    meta = torch.load(save_path / f"{prefix}_metadata.pt", map_location='cpu')
    
    features = {
        'hidden_states': {},
        'attention_weights': {},
        'outputs': {},
        **meta,
    }
    
    # Load hidden states
    for layer_idx in meta['layers_saved']:
        path = save_path / f"{prefix}_hidden_layer{layer_idx}.pt"
        if path.exists():
            features['hidden_states'][layer_idx] = torch.load(path, map_location='cpu')
    
    # Load attention weights
    for f in save_path.glob(f"{prefix}_attn_layer*.pt"):
        layer_idx = int(f.stem.split('layer')[-1])
        features['attention_weights'][layer_idx] = torch.load(f, map_location='cpu')
    
    # Load outputs
    for f in save_path.glob(f"{prefix}_output_*.pt"):
        key = f.stem.replace(f"{prefix}_output_", "")
        features['outputs'][key] = torch.load(f, map_location='cpu')
    
    return features


def main():
    parser = argparse.ArgumentParser(description='Extract Pi3 intermediate features')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to images directory or video file')
    parser.add_argument('--save_dir', type=str, default='./extracted_features',
                       help='Directory to save extracted features')
    parser.add_argument('--prefix', type=str, default='scene',
                       help='Filename prefix for saved features')
    parser.add_argument('--layers_to_save', type=int, nargs='+', 
                       default=[11, 12, 13, 23, 35],
                       help='Decoder layer indices to save')
    parser.add_argument('--save_attention_weights', action='store_true',
                       help='Also save full attention weight matrices')
    parser.add_argument('--max_frames', type=int, default=10,
                       help='Maximum number of frames to process')
    parser.add_argument('--interval', type=int, default=1,
                       help='Frame sampling interval')
    parser.add_argument('--ckpt', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run on')
    
    args = parser.parse_args()
    
    # Load model
    print("Loading Pi3 model...")
    if args.ckpt:
        model = Pi3()
        state_dict = torch.load(args.ckpt, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    else:
        model = Pi3.from_pretrained("yyfz233/Pi3")
    
    model = model.to(args.device).eval()
    print(f"Model loaded on {args.device}")
    
    # Load images
    print(f"Loading images from {args.data_path}...")
    imgs = load_images_as_tensor(args.data_path, interval=args.interval)
    
    # Limit frames
    if imgs.shape[0] > args.max_frames:
        # Sample evenly
        indices = torch.linspace(0, imgs.shape[0] - 1, args.max_frames).long()
        imgs = imgs[indices]
    
    print(f"Processing {imgs.shape[0]} frames, resolution {imgs.shape[2]}x{imgs.shape[3]}")
    
    # Extract features
    extractor = Pi3FeatureExtractor(
        model=model,
        layers_to_save=args.layers_to_save,
        save_attention=args.save_attention_weights,
    )
    
    imgs = imgs.to(args.device)
    features = extractor.extract(imgs, compute_attention=args.save_attention_weights)
    
    # Save
    save_features(features, args.save_dir, args.prefix)
    
    # Cleanup
    extractor.remove_hooks()
    print("Done!")


if __name__ == '__main__':
    main()
