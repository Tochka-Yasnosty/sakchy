import torch
from algo.base_algo.simclr import SimCLR_base


def test_nt_xent_loss_identical_inputs():
    torch.manual_seed(42)
    z = torch.randn(8, 128)
    loss = SimCLR_base.nt_xent_loss(z, z, temperature=0.5)
    assert loss.ndim == 0, "Loss should be a scalar"
    assert torch.isfinite(loss), "Loss should be finite"


def test_nt_xent_loss_decreases_with_similar_pairs():
    torch.manual_seed(42)
    z = torch.randn(8, 128)
    loss_identical = SimCLR_base.nt_xent_loss(z, z, temperature=0.5)
    z2 = torch.randn(8, 128)
    loss_random = SimCLR_base.nt_xent_loss(z, z2, temperature=0.5)
    assert loss_identical < loss_random, (
        f"Loss with identical pairs ({loss_identical:.4f}) should be less than "
        f"loss with random pairs ({loss_random:.4f})"
    )
