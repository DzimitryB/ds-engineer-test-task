"""One entry point for all models: the same input and output for each."""

from typing import Any

import numpy as np
import torch

from .interface import IMAGE_SHAPE, DigitClassificationInterface
from .models import CNNModel, RandomForestModel, RandomModel

MODELS: dict[str, type[DigitClassificationInterface[Any]]] = {
    "cnn": CNNModel,
    "rf": RandomForestModel,
    "rand": RandomModel,
}
"""Available algorithms. A new model is added with one line here."""


class DigitClassifier:
    """Classifies a ``28 x 28 x 1`` image with the chosen algorithm.

    >>> import numpy as np
    >>> classifier = DigitClassifier("rand")
    >>> 0 <= classifier.predict(np.zeros((28, 28, 1))) <= 9
    True
    """

    def __init__(self, algorithm: str, **model_kwargs: Any) -> None:
        """Create the model for ``algorithm``: one of the keys of ``MODELS``.

        ``model_kwargs`` go to the model's constructor, e.g. trained weights.
        """
        if algorithm not in MODELS:
            raise ValueError(
                f"unknown algorithm {algorithm!r}, expected one of {sorted(MODELS)}"
            )
        self.algorithm = algorithm
        self.model = MODELS[algorithm](**model_kwargs)

    def predict(self, image: np.ndarray | torch.Tensor) -> int:
        """Return the digit, ``0``-``9``, for one ``28 x 28 x 1`` image.

        Pixel values are used as given (not rescaled).
        """
        if isinstance(image, torch.Tensor):
            # np.asarray fails on a tensor that requires grad or lives on a GPU.
            image = image.detach().cpu().numpy()
        image = np.asarray(image, dtype=np.float32)
        if image.shape != IMAGE_SHAPE:
            raise ValueError(
                f"expected image of shape {IMAGE_SHAPE}, got {image.shape}"
            )
        # NaN would not fail: the CNN and the forest still return some digit.
        if not np.isfinite(image).all():
            raise ValueError("image contains NaN or infinite values")
        return self.model.predict(self.model.prepare(image))

    def train(self, *args: Any, **kwargs: Any) -> None:
        """Delegate to the model; training is out of scope, so it raises
        ``NotImplementedError``."""
        self.model.train(*args, **kwargs)
