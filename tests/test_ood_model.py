import numpy as np
from latent_gen.ood_model import GaussianMixtureOOD


def test_gaussian_mixture_ood_fit_and_score():
    np.random.seed(42)
    model = GaussianMixtureOOD(n_components=2, n_features=32)
    x = {"Train": np.random.randn(100, 32).astype(np.float32)}
    y = {"Train": np.zeros(100, dtype=np.int64)}
    model.fit(x, y)
    scores = model.get_score(x["Train"])
    assert scores.shape == (100,)
    assert np.all(np.isfinite(scores))


def test_gaussian_mixture_ood_anomaly_separation():
    np.random.seed(42)
    normal_data = np.random.randn(100, 16).astype(np.float32) * 0.1
    anomaly_data = np.random.randn(20, 16).astype(np.float32) * 0.1 + 10.0
    model = GaussianMixtureOOD(n_components=1, n_features=16)
    x = {"Train": normal_data}
    y = {"Train": np.zeros(100, dtype=np.int64)}
    model.fit(x, y)
    normal_scores = model.get_score(normal_data)
    anomaly_scores = model.get_score(anomaly_data)
    assert anomaly_scores.mean() > normal_scores.mean()


def test_ood_model_save_load(tmp_path):
    np.random.seed(42)
    model = GaussianMixtureOOD(n_components=1, n_features=16)
    x = {"Train": np.random.randn(50, 16).astype(np.float32)}
    y = {"Train": np.zeros(50, dtype=np.int64)}
    model.fit(x, y)
    scores_before = model.get_score(x["Train"])
    model.save_model(str(tmp_path))
    loaded = model.load_model(str(tmp_path))
    scores_after = loaded.get_score(x["Train"])
    assert np.allclose(scores_before, scores_after)
