import pytest
import torch


@pytest.fixture
def small_latent_data():
    torch.manual_seed(42)
    return torch.randn(64, 32)  # 64 samples, 32-dim latent
