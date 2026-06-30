import torch
from latent_gen.gmm_general import GMM


def test_gmm_fit_reduces_entropy():
    torch.manual_seed(42)
    x = torch.randn(200, 16)
    gmm = GMM(n_components=1, n_dims=16)
    log_prob_before = gmm.log_prob(x, to_mean=True).item()
    gmm.fit(x)
    log_prob_after = gmm.log_prob(x, to_mean=True).item()
    assert log_prob_after > log_prob_before


def test_gmm_score_samples_shape():
    torch.manual_seed(0)
    x = torch.randn(50, 16)
    gmm = GMM(n_components=1, n_dims=16)
    gmm.fit(x)
    scores = gmm.score_samples(x)
    assert scores.shape == (50,)


def test_gmm_anomaly_scoring():
    torch.manual_seed(42)
    normal = torch.randn(100, 16) * 0.1
    anomalies = torch.randn(20, 16) * 0.1 + 5.0
    gmm = GMM(n_components=1, n_dims=16)
    gmm.fit(normal)
    score_normal = gmm.get_scores(normal)
    score_anomalies = gmm.get_scores(anomalies)
    assert score_anomalies.mean() > score_normal.mean()


def test_gmm_multi_component_fit():
    torch.manual_seed(7)
    x = torch.randn(300, 8)
    gmm = GMM(n_components=4, n_dims=8)
    gmm.fit(x)
    assert (gmm.pis > 0).all(), "All mixture weights should be positive"
    assert abs(gmm.pis.sum().item() - 1.0) < 0.01, "Mixture weights should sum to 1"


def test_gmm_preprocessing_normalization():
    gmm = GMM(n_components=1, n_dims=8)
    means = torch.zeros(1, 8)
    stds = torch.ones(1, 8)
    gmm.init_preprocessing(means, stds)
    assert torch.allclose(gmm.in_means, means)
    assert torch.allclose(gmm.in_stds, stds + 1e-5)
