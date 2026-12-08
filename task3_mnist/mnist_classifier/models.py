"""Three digit classification models with different input formats.

Training is out of scope, so by default the CNN has randomly initialised
weights and the random forest is fitted on random noise: both return valid
but meaningless digits. Pass trained weights or a fitted forest to get real
predictions.
"""

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from .interface import DigitClassificationInterface


def _check_shape(x: np.ndarray | torch.Tensor, shape: tuple[int, ...]) -> None:
    if tuple(x.shape) != shape:
        raise ValueError(f"expected input of shape {shape}, got {tuple(x.shape)}")


class CNNModel(DigitClassificationInterface[torch.Tensor]):
    """A small convolutional network. Input: a ``28 x 28 x 1`` tensor."""

    def __init__(self, state_dict: dict | None = None, seed: int = 0) -> None:
        """Build the network; load ``state_dict`` if given, else random weights.

        The seed is applied inside ``fork_rng`` so that creating a model does
        not change the caller's global PyTorch random state.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = self._build()
        if state_dict is not None:
            self.network.load_state_dict(state_dict)
        self.network.eval()

    @staticmethod
    def _build() -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def prepare(self, image: np.ndarray) -> torch.Tensor:
        # Always copy: PyTorch cannot wrap a view with negative strides (a
        # flipped image, image[::-1]) and warns on a read-only array.
        return torch.from_numpy(np.array(image, dtype=np.float32))

    def predict(self, x: torch.Tensor) -> int:
        _check_shape(x, (28, 28, 1))
        with torch.no_grad():
            return int(self.network(self.to_batch(x)).argmax(dim=1).item())

    @staticmethod
    def to_batch(x: torch.Tensor) -> torch.Tensor:
        """Height x width x channel -> batch x channel x height x width.

        ``permute(2, 0, 1)`` keeps rows as rows; ``permute(2, 1, 0)`` would
        silently feed the network a transposed image of the same shape.
        """
        return x.permute(2, 0, 1).unsqueeze(0).float()


class RandomForestModel(DigitClassificationInterface[np.ndarray]):
    """A random forest. Input: a flat array of 784 pixels."""

    def __init__(
        self, forest: RandomForestClassifier | None = None, seed: int = 0
    ) -> None:
        """Use a fitted ``forest`` if given, else a placeholder fitted on noise.

        scikit-learn cannot predict with an unfitted forest, and training is
        out of scope, so the placeholder is fitted on random images with
        labels ``0``-``9``.
        """
        if forest is None:
            rng = np.random.default_rng(seed)
            forest = RandomForestClassifier(n_estimators=10, random_state=seed)
            forest.fit(rng.random((100, 784)), np.arange(100) % 10)
        self.forest = forest

    def prepare(self, image: np.ndarray) -> np.ndarray:
        return np.asarray(image).reshape(-1)

    def predict(self, x: np.ndarray) -> int:
        _check_shape(x, (784,))
        return int(self.forest.predict(x.reshape(1, -1))[0])


class RandomModel(DigitClassificationInterface[np.ndarray]):
    """Returns a random digit. Input: the ``10 x 10`` centre crop."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def prepare(self, image: np.ndarray) -> np.ndarray:
        # (28 - 10) / 2 = 9 pixels are cut from each side.
        return np.asarray(image)[9:19, 9:19, 0]

    def predict(self, x: np.ndarray) -> int:
        _check_shape(x, (10, 10))
        return int(self.rng.integers(0, 10))
