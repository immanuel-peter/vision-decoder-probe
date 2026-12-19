import pytest
import torch

from vdp.prune import (
    RULES,
    TokenPruner,
    _keep_sequence_indices,
    compute_redundancy_metrics,
)


@pytest.mark.parametrize("grid_hw", [(10, 10), (14, 14), (16, 16)])
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("rate", [1.0, 0.75, 0.50, 0.25, 0.10])
def test_token_pruner_counts_sorted_and_unique(grid_hw, rule, rate):
    pruner = TokenPruner(grid_hw)
    idx = pruner.select(rule, rate, seed=0)
    expected_k = pruner.keep_count(rate)
    assert idx.dtype == torch.long
    assert idx.shape == (expected_k,)
    assert int(idx.min().item()) >= 0
    assert int(idx.max().item()) < pruner.num_tokens
    assert torch.equal(idx, idx.unique(sorted=True))


def test_token_pruner_random_is_seeded_and_distinct():
    pruner = TokenPruner((14, 14))
    a1 = pruner.select("random", 0.5, seed=0)
    a2 = pruner.select("random", 0.5, seed=0)
    b = pruner.select("random", 0.5, seed=1)
    assert torch.equal(a1, a2)
    assert not torch.equal(a1, b)


def test_token_pruner_uniform_forms_exact_square_subgrid_at_quarter():
    pruner = TokenPruner((14, 14))
    idx = pruner.select("uniform", 0.25)
    assert len(idx) == 49
    rows = idx // 14
    cols = idx % 14
    assert len(rows.unique()) == 7
    assert len(cols.unique()) == 7


def test_token_pruner_edges_first_keeps_center_and_drops_corners():
    pruner = TokenPruner((10, 10))
    idx = pruner.select("edges_first", 0.36)
    kept = set(idx.tolist())
    assert len(kept) == 36
    # All 4 outer corners must be dropped; center 4x4 (rows 3..6, cols 3..6) must be kept
    for corner in (0, 9, 90, 99):
        assert corner not in kept
    for r in range(3, 7):
        for c in range(3, 7):
            assert r * 10 + c in kept


def test_keep_sequence_indices_preserves_prefix_and_suffix():
    patch_indices = torch.arange(4, 20, dtype=torch.long)
    keep_patch = torch.tensor([0, 5, 10, 15], dtype=torch.long)
    keep_seq = _keep_sequence_indices(seq_len=25, patch_indices=patch_indices, keep_patch_idx=keep_patch)
    expected = torch.tensor([0, 1, 2, 3, 4, 9, 14, 19, 20, 21, 22, 23, 24], dtype=torch.long)
    assert torch.equal(keep_seq, expected)


def test_compute_redundancy_metrics_distinguishes_constant_vs_orthogonal():
    # Identical tokens -> cosine ~1, effective rank ~1
    base = torch.randn(4, 1, 32)
    identical = base.expand(4, 16, 32) + 1e-4 * torch.randn(4, 16, 32)
    red_high = compute_redundancy_metrics(identical)

    # Orthogonal tokens -> cosine ~0, effective rank ~16
    eye = torch.eye(16, 32).unsqueeze(0).expand(4, 16, 32).contiguous()
    red_low = compute_redundancy_metrics(eye)

    assert red_high["mean_pairwise_cosine"] > 0.99
    assert red_low["mean_pairwise_cosine"] < 0.05
    assert red_high["effective_rank"] < red_low["effective_rank"]
    assert red_low["normalized_effective_rank"] > 0.9
