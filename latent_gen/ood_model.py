from abc import abstractmethod
import os
import numpy as np
import torch
import joblib

from latent_gen.gmm_general import GMM


class Abstract_OOD():
    """Abstract base class for one-class out-of-distribution detectors."""

    name = 'Abstract_OOD'

    def __init__(self):
        pass

    @abstractmethod
    def fit(self, X: dict, Y: dict, *args, **kwargs) -> None:
        """Fits the OOD model on training data.

        Args:
            X: Dict mapping split names (e.g. 'Train') to feature arrays of shape (N, D).
            Y: Dict mapping split names to integer label arrays of shape (N,).
        """
        pass

    @abstractmethod
    def get_score(self, X: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Returns anomaly scores for the given samples.

        Higher score means more anomalous (likely OOD).

        Args:
            X: Feature matrix of shape (N, D).

        Returns:
            Anomaly score array of shape (N,).
        """
        pass

    def setup(self, *args, **kwargs):
        pass

    def save_model(self, save_path: str, filename: str = 'finalized_model.sav') -> None:
        """Serialises the model to disk using joblib.

        Args:
            save_path: Directory where the model file will be written.
            filename: Name of the output file.
        """
        joblib.dump(self, os.path.join(save_path, filename))

    def load_model(self, save_path: str, filename: str = 'finalized_model.sav') -> 'Abstract_OOD':
        """Loads a previously saved model from disk.

        Args:
            save_path: Directory containing the saved model file.
            filename: Name of the model file.

        Returns:
            Loaded model instance, or self if no file is found.
        """
        model_path = os.path.join(save_path, filename)
        if os.path.isfile(model_path):
            try:
                model = joblib.load(model_path)
            except Exception as exc:
                raise Exception("Unexpected Exception Occured while loading: \n{}".format(model_path)) from exc
            return model
        else:
            print("No saved Model at path: {}".format(model_path))
            return self

class GaussianMixtureOOD(Abstract_OOD):
    """OOD detector based on a Gaussian Mixture Model fitted on healthy latents.

    Scores are negative log-likelihoods: higher score = more anomalous.
    """

    name = "GMM"

    def __init__(self, n_components: int = 1, n_features: int = 512, *args, **kwargs):
        """Initialises the GMM-based OOD detector.

        Args:
            n_components: Number of Gaussian components.
            n_features: Dimensionality of the latent feature space.
        """
        super().__init__()
        self.model = GMM(n_dims=n_features, n_components=n_components)
        self.name = self.name + " {} Comp".format(n_components)
        self.threshold = None
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.model = self.model.to(self.device)

    def _fit(self, X: np.ndarray, Y: np.ndarray, c: int = 0) -> None:
        """Fits the GMM on samples from class c.

        Args:
            X: Feature matrix of shape (N, D).
            Y: Label array of shape (N,).
            c: Class label for healthy/normal samples (default 0).
        """
        print(X.shape, Y.shape)
        X_tr = X[Y.flatten() == c]
        X_tr = torch.Tensor(X_tr).to(self.device)
        self.model.fit(X_tr)

    def fit(self, X: dict, Y: dict, c: int = 0, *args, **kwargs) -> None:
        """Fits the GMM on the 'Train' split of healthy samples.

        Args:
            X: Dict with at least a 'Train' key mapping to a feature array (N, D).
            Y: Dict with at least a 'Train' key mapping to integer labels (N,).
            c: Label value that identifies healthy/normal samples.
        """
        self._fit(X['Train'], Y["Train"], c=c)

    def get_score(self, X: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Returns anomaly scores (negative log-likelihood) for each sample.

        Args:
            X: Feature matrix of shape (N, D).

        Returns:
            Anomaly score array of shape (N,). Higher means more anomalous.
        """
        X_ = torch.Tensor(X).to(self.device)
        return -self.model.score_samples(X_).detach().to('cpu').numpy()
