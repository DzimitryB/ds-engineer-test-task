"""Tests for DigitClassifier and the three models."""

import warnings

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier

from mnist_classifier import (
    MODELS,
    CNNModel,
    DigitClassificationInterface,
    DigitClassifier,
    RandomForestModel,
    RandomModel,
)

ALGORITHMS = ["cnn", "rf", "rand"]


@pytest.fixture
def image() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, size=(28, 28, 1)).astype(float)


# --- DigitClassifier: same input and output for every algorithm -------------


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_returns_a_digit(algorithm: str, image: np.ndarray) -> None:
    result = DigitClassifier(algorithm).predict(image)
    assert type(result) is int  # a plain int, not numpy.int64 or a tensor
    assert 0 <= result <= 9


def test_algorithms_match_the_assignment() -> None:
    assert set(MODELS) == set(ALGORITHMS)


def test_unknown_algorithm_lists_the_valid_ones() -> None:
    with pytest.raises(ValueError, match=r"unknown algorithm 'svm'.*'cnn'"):
        DigitClassifier("svm")


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("shape", [(28, 28), (784,), (28, 28, 3), (1, 28, 28)])
def test_rejects_wrong_image_shape(algorithm: str, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="expected image of shape"):
        DigitClassifier(algorithm).predict(np.zeros(shape))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_accepts_uint8_and_flipped_images(algorithm: str, image: np.ndarray) -> None:
    """MNIST comes as uint8; a flipped view has negative strides, which
    torch.as_tensor cannot wrap without a copy."""
    pixels = image.astype(np.uint8)
    classifier = DigitClassifier(algorithm)
    for variant in (pixels, pixels[::-1], pixels[:, ::-1]):
        assert 0 <= classifier.predict(variant) <= 9


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_accepts_other_input_containers(algorithm: str, image: np.ndarray) -> None:
    """Read-only arrays, transposed and Fortran-ordered views, tensors that
    require grad, nested lists: all must work and raise no warnings."""
    read_only = image.copy()
    read_only.flags.writeable = False
    variants = [
        read_only,
        image.transpose(1, 0, 2),
        np.asfortranarray(image),
        torch.tensor(image, requires_grad=True),
        image.tolist(),
    ]
    classifier = DigitClassifier(algorithm)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for variant in variants:
            assert 0 <= classifier.predict(variant) <= 9


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_does_not_modify_the_input(
    algorithm: str, dtype: type, image: np.ndarray
) -> None:
    # float32 matters most: it is passed on without a copy.
    image = image.astype(dtype)
    snapshot = image.copy()
    DigitClassifier(algorithm).predict(image)
    np.testing.assert_array_equal(image, snapshot)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_rejects_non_finite_pixels(algorithm: str, bad: float) -> None:
    image = np.zeros((28, 28, 1))
    image[5, 5, 0] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        DigitClassifier(algorithm).predict(image)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_train_is_not_implemented(algorithm: str) -> None:
    with pytest.raises(NotImplementedError):
        DigitClassifier(algorithm).train()


def test_model_kwargs_reach_the_model(image: np.ndarray) -> None:
    """A fitted forest passed through DigitClassifier is the one that predicts."""
    forest = RandomForestClassifier(n_estimators=3, random_state=0)
    forest.fit(np.zeros((4, 784)), [7, 7, 7, 7])
    assert DigitClassifier("rf", forest=forest).predict(image) == 7


def test_new_model_plugs_in_without_changing_the_classifier(
    monkeypatch: pytest.MonkeyPatch, image: np.ndarray
) -> None:
    class BrightnessModel(DigitClassificationInterface[float]):
        def prepare(self, image: np.ndarray) -> float:
            return float(image.mean())

        def predict(self, x: float) -> int:
            return int(x) % 10

    monkeypatch.setitem(MODELS, "brightness", BrightnessModel)
    assert DigitClassifier("brightness").predict(image) == int(image.mean()) % 10


def test_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        DigitClassificationInterface()  # type: ignore[abstract]


# --- Each model: its own input format ---------------------------------------


def test_cnn_takes_a_28x28x1_tensor(image: np.ndarray) -> None:
    model = CNNModel()
    x = model.prepare(image)
    assert isinstance(x, torch.Tensor)
    assert tuple(x.shape) == (28, 28, 1)
    assert 0 <= model.predict(x) <= 9


def test_cnn_reads_the_image_the_right_way_up() -> None:
    """Every pixel has a unique value (row * 28 + col), so a transposed or
    flipped image would not match - the shape alone would not reveal it."""
    image = np.arange(784, dtype=np.float32).reshape(28, 28, 1)
    model = CNNModel()
    batch = model.to_batch(model.prepare(image))
    assert tuple(batch.shape) == (1, 1, 28, 28)
    assert torch.equal(batch[0, 0], torch.from_numpy(image[:, :, 0]))


def same_weights(a: CNNModel, b: CNNModel) -> bool:
    first, second = a.network.state_dict(), b.network.state_dict()
    return all(torch.equal(first[name], second[name]) for name in first)


def test_cnn_weights_depend_only_on_the_seed() -> None:
    torch.manual_seed(1)
    model = CNNModel(seed=0)
    torch.manual_seed(2)
    assert same_weights(model, CNNModel(seed=0))
    assert not same_weights(model, CNNModel(seed=1))


def test_cnn_does_not_change_global_torch_random_state() -> None:
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    CNNModel(seed=7)
    assert torch.equal(torch.rand(3), expected)


def test_cnn_loads_given_weights(image: np.ndarray) -> None:
    """Weights that always favour class 3 must make the CNN predict 3."""
    state = CNNModel().network.state_dict()
    state["7.weight"] = torch.zeros_like(state["7.weight"])
    state["7.bias"] = torch.zeros(10)
    state["7.bias"][3] = 1.0
    model = CNNModel(state_dict=state)
    assert model.predict(model.prepare(image)) == 3


def test_random_forest_flattens_row_by_row() -> None:
    """Pixel (row, col) must land at index row * 28 + col, as in MNIST's
    784-column format, also for a Fortran-ordered array."""
    image = np.arange(784, dtype=np.float32).reshape(28, 28, 1)
    model = RandomForestModel()
    np.testing.assert_array_equal(model.prepare(image), np.arange(784))
    np.testing.assert_array_equal(
        model.prepare(np.asfortranarray(image)), np.arange(784)
    )


def test_random_forest_takes_784_pixels(image: np.ndarray) -> None:
    model = RandomForestModel()
    x = model.prepare(image)
    assert x.shape == (784,)
    np.testing.assert_array_equal(x, image.reshape(-1))


def test_random_model_takes_the_centre_crop() -> None:
    image = np.arange(28 * 28, dtype=float).reshape(28, 28, 1)
    crop = RandomModel().prepare(image)
    assert crop.shape == (10, 10)
    np.testing.assert_array_equal(crop, image[9:19, 9:19, 0])
    assert crop[0, 0] == 9 * 28 + 9  # top-left pixel of the crop


def test_random_model_covers_all_digits() -> None:
    model = RandomModel(seed=0)
    crop = np.zeros((10, 10))
    assert {model.predict(crop) for _ in range(500)} == set(range(10))


@pytest.mark.parametrize(
    ("model", "bad_input"),
    [
        (CNNModel(), torch.zeros(1, 28, 28)),
        (RandomForestModel(), np.zeros((28, 28))),
        (RandomModel(), np.zeros((28, 28))),
    ],
    ids=["cnn", "rf", "rand"],
)
def test_models_reject_input_in_another_format(
    model: DigitClassificationInterface, bad_input: object
) -> None:
    with pytest.raises(ValueError, match="expected input of shape"):
        model.predict(bad_input)


@pytest.mark.parametrize("model_class", [CNNModel, RandomForestModel, RandomModel])
def test_models_do_not_train(model_class: type[DigitClassificationInterface]) -> None:
    with pytest.raises(NotImplementedError, match="does not support training"):
        model_class().train()
