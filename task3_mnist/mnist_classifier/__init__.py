"""MNIST digit classification behind one interface."""

from .classifier import MODELS, DigitClassifier
from .interface import DigitClassificationInterface
from .models import CNNModel, RandomForestModel, RandomModel

__all__ = [
    "MODELS",
    "CNNModel",
    "DigitClassificationInterface",
    "DigitClassifier",
    "RandomForestModel",
    "RandomModel",
]
