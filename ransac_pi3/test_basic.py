"""Basic unit test for geometry verifier."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from ransac_pi3.geometry_verifier import GeometryVerifier
from ransac_pi3.analysis import (
    compute_token_reciprocity_from_saved,
    compute_token_entropy_from_saved,
    compare_selection_strategies,
    analyze_pruning_impact,
)


def test_geometry_verifier():
    """Test that the geometry verifier produces valid outputs."""
    B, N, hw = 1, 3, 100
    num_heads = 16

    # Random attention weights (simulating global attention)
    attn = torch.randn(B, num_heads, N * hw, N * hw).softmax(dim=-1)

    # Create verifier (reciprocity only, no reprojection)
    verifier = GeometryVerifier(
        num_heads=num_heads,
        inlier_ratio=0.5,
        use_reprojection=False,
        use_soft_mask=True,
    )

    # Run verification
    result = verifier(
        attn_weights=attn,
        B=B, N=N, hw=hw,
        patch_h=10, patch_w=10,
        target_ratio=0.5,
    )

    assert result['mask'].shape == (B, N, hw), f"Expected {(B, N, hw)}, got {result['mask'].shape}"
    assert result['score'].shape == (B, N, hw), f"Expected {(B, N, hw)}, got {result['score'].shape}"
    assert result['mask'].min() >= 0 and result['mask'].max() <= 1, "Mask should be in [0, 1]"
    assert result['score'].min() >= 0, "Scores should be non-negative"
    
    print("[PASS] test_geometry_verifier")


def test_geometry_verifier_hard_mask():
    """Test hard mask mode."""
    B, N, hw = 1, 2, 50
    num_heads = 8

    attn = torch.randn(B, num_heads, N * hw, N * hw).softmax(dim=-1)

    verifier = GeometryVerifier(
        num_heads=num_heads,
        inlier_ratio=0.5,
        use_reprojection=False,
        use_soft_mask=False,
    )

    result = verifier(attn_weights=attn, B=B, N=N, hw=hw, patch_h=5, patch_w=10)
    
    # Hard mask should be binary
    unique_vals = result['mask'].unique()
    assert all(v in [0.0, 1.0] for v in unique_vals), f"Hard mask should be binary, got {unique_vals}"
    
    # Should keep approximately inlier_ratio of tokens
    kept_ratio = result['mask'].mean().item()
    assert 0.3 < kept_ratio < 0.7, f"Expected ~0.5 kept ratio, got {kept_ratio}"
    
    print("[PASS] test_geometry_verifier_hard_mask")


def test_analysis_reciprocity():
    """Test offline reciprocity analysis."""
    N = 3
    hw = 105  # 5 register + 100 patch tokens
    num_heads = 16
    
    attn = torch.randn(num_heads, N * hw, N * hw).softmax(dim=-1)
    
    scores = compute_token_reciprocity_from_saved(attn, N, patch_start_idx=5)
    
    hw_patch = hw - 5
    assert scores.shape == (N, hw_patch), f"Expected {(N, hw_patch)}, got {scores.shape}"
    assert scores.min() >= 0, "Reciprocity scores should be non-negative"
    
    print("[PASS] test_analysis_reciprocity")


def test_analysis_entropy():
    """Test offline entropy analysis."""
    N = 3
    hw = 105
    num_heads = 16
    
    attn = torch.randn(num_heads, N * hw, N * hw).softmax(dim=-1)
    
    entropy = compute_token_entropy_from_saved(attn, N, patch_start_idx=5)
    
    hw_patch = hw - 5
    assert entropy.shape == (N, hw_patch), f"Expected {(N, hw_patch)}, got {entropy.shape}"
    assert entropy.min() >= 0, "Entropy should be non-negative"
    
    print("[PASS] test_analysis_entropy")


def test_compare_strategies():
    """Test strategy comparison."""
    N = 2
    hw = 55  # 5 register + 50 patch
    num_heads = 8
    
    attn = torch.randn(num_heads, N * hw, N * hw).softmax(dim=-1)
    
    masks = compare_selection_strategies(attn, N, patch_start_idx=5, ratio=0.5)
    
    hw_patch = 50
    expected_strategies = ['reciprocity', 'low_entropy', 'attn_magnitude', 'random', 'uniform_spatial']
    
    for name in expected_strategies:
        assert name in masks, f"Missing strategy: {name}"
        assert masks[name].shape == (N, hw_patch), f"{name}: expected {(N, hw_patch)}, got {masks[name].shape}"
        kept = masks[name].float().mean().item()
        # Should keep approximately 50% (some variation expected for small sizes)
        assert 0.2 < kept < 0.8, f"{name}: unexpected keep ratio {kept}"
    
    print("[PASS] test_compare_strategies")


def test_pruning_analysis():
    """Test pruning impact analysis."""
    N = 3
    hw_patch = 100
    
    scores = torch.rand(N, hw_patch)
    ratios = [0.3, 0.5, 0.7]
    
    analysis = analyze_pruning_impact(scores, ratios=ratios)
    
    assert len(analysis['kept_tokens']) == len(ratios)
    assert len(analysis['mean_score_kept']) == len(ratios)
    
    # Kept tokens should have higher mean score than removed
    for i in range(len(ratios)):
        if ratios[i] < 1.0:
            assert analysis['mean_score_kept'][i] >= analysis['mean_score_removed'][i], \
                f"Kept should score higher at ratio {ratios[i]}"
    
    print("[PASS] test_pruning_analysis")


if __name__ == '__main__':
    test_geometry_verifier()
    test_geometry_verifier_hard_mask()
    test_analysis_reciprocity()
    test_analysis_entropy()
    test_compare_strategies()
    test_pruning_analysis()
    print("\n" + "=" * 40)
    print("ALL TESTS PASSED!")
    print("=" * 40)
