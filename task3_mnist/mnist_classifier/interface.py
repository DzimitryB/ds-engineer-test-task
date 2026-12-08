"""The common interface every digit classification model implements."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

IMAGE_SHAPE = (28, 28, 1)
"""Shape of the image :class:`DigitClassifier` accepts: height, width, channel."""


class DigitClassificationInterface[InputT](ABC):
    """A model that classifies one handwritten digit image.

    Each model has its own input format (a tensor, a flat array, a crop...),
    so a model also knows how to build that input from the common
    ``28 x 28 x 1`` image. This keeps :class:`DigitClassifier` free of
    model-specific code: a new model only has to implement this interface.

    ``InputT`` is the model's input type, so a type checker sees that
    ``CNNModel.predict`` takes a tensor and ``RandomForestModel.predict`` an
    array, while both implement the same interface.
    """

    @abstractmethod
    def prepare(self, image: np.ndarray) -> InputT:
        """Convert a ``28 x 28 x 1`` image into this model's input format."""

    @abstractmethod
    def predict(self, x: InputT) -> int:
        """Return the predicted digit, ``0``-``9``, for one input in this
        model's own format."""

    def train(self, *args: Any, **kwargs: Any) -> None:
        """Training is out of scope for this task."""
        raise NotImplementedError(f"{type(self).__name__} does not support training")
