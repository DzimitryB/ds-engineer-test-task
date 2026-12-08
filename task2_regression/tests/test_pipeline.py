"""Tests for train.py and predict.py on a small synthetic dataset.

The synthetic data follows the same rule as the real data
(``target = f6 ** 2 + f7``, all other features noise), so the tests do not
need the original CSV files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import predict
import train
from model import FEATURE_COLUMNS, build_model, load_features, make_features


def synthetic(rows: int, seed: int, with_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.uniform(0, 15, (rows, 53)), columns=FEATURE_COLUMNS)
    data["6"] = rng.choice([-1, 1], rows) * np.sqrt(rng.integers(0, 100, rows))
    data["7"] = rng.random(rows)
    if with_target:
        data["target"] = data["6"] ** 2 + data["7"]
    return data


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    paths = {
        "train": tmp_path / "train.csv",
        "test": tmp_path / "test.csv",
        "model": tmp_path / "model.joblib",
        "out": tmp_path / "predictions.csv",
    }
    synthetic(2000, seed=0).to_csv(paths["train"], index=False)
    synthetic(300, seed=1, with_target=False).to_csv(paths["test"], index=False)
    return paths


def test_train_then_predict_end_to_end(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        train.main(["--data", str(files["train"]), "--model-out", str(files["model"])])
        == 0
    )
    assert "CV RMSE" in capsys.readouterr().out

    args = ["--model", str(files["model"]), "--input", str(files["test"])]
    assert predict.main([*args, "--output", str(files["out"])]) == 0

    test = pd.read_csv(files["test"])
    predictions = pd.read_csv(files["out"])
    assert list(predictions.columns) == ["target"]
    assert len(predictions) == len(test)
    # Row order is preserved: each prediction matches its own input row.
    expected = test["6"] ** 2 + test["7"]
    np.testing.assert_allclose(predictions["target"], expected, atol=1e-9)


def test_model_learns_the_coefficients() -> None:
    data = synthetic(500, seed=2)
    model = build_model().fit(data[FEATURE_COLUMNS], data["target"])
    regression = model.named_steps["regression"]
    np.testing.assert_allclose(regression.coef_, [1.0, 1.0], atol=1e-9)
    assert abs(regression.intercept_) < 1e-9


def test_make_features() -> None:
    frame = pd.DataFrame({"6": [-3.0, 2.0], "7": [0.5, 0.25]})
    result = make_features(frame)
    assert list(result.columns) == ["6_squared", "7"]
    np.testing.assert_allclose(result["6_squared"], [9.0, 4.0])


def test_column_order_in_the_file_does_not_matter(tmp_path: Path) -> None:
    data = synthetic(10, seed=3, with_target=False)
    shuffled = tmp_path / "shuffled.csv"
    data[FEATURE_COLUMNS[::-1]].to_csv(shuffled, index=False)
    pd.testing.assert_frame_equal(load_features(shuffled), data[FEATURE_COLUMNS])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.drop(columns="6"), "missing feature columns"),
        (lambda d: d.assign(**{"7": np.nan}), "missing values"),
        (lambda d: d.assign(**{"6": np.inf}), "infinite values"),
        (lambda d: d.assign(**{"7": "x"}), "must be numeric"),
    ],
    ids=["missing column", "nan", "inf", "text"],
)
def test_predict_rejects_bad_input(
    files: dict[str, Path],
    tmp_path: Path,
    change,
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    train.main(["--data", str(files["train"]), "--model-out", str(files["model"])])
    bad = tmp_path / "bad.csv"
    change(synthetic(5, seed=4, with_target=False)).to_csv(bad, index=False)
    args = ["--model", str(files["model"]), "--input", str(bad)]
    assert predict.main([*args, "--output", str(files["out"])]) == 1
    assert message in capsys.readouterr().err
    assert not files["out"].exists()


def test_train_reports_missing_file(tmp_path: Path) -> None:
    out = tmp_path / "model.joblib"
    assert (
        train.main(["--data", str(tmp_path / "nope.csv"), "--model-out", str(out)]) == 1
    )
    assert not out.exists()


def test_train_rejects_infinite_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "train.csv"
    synthetic(20, seed=5).assign(target=np.inf).to_csv(data, index=False)
    out = tmp_path / "model.joblib"
    assert train.main(["--data", str(data), "--model-out", str(out)]) == 1
    assert "infinite values" in capsys.readouterr().err
    assert not out.exists()


def test_train_rejects_bad_number_of_folds(
    files: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--data", str(files["train"]), "--model-out", str(files["model"])]
    with pytest.raises(SystemExit):
        train.main([*args, "--folds", "1"])
    assert train.main([*args, "--folds", "5000"]) == 1
    assert "more than 2000 rows" in capsys.readouterr().err
    assert not files["model"].exists()
