"""Predict the target for a CSV of features with a trained model.

Usage::

    python predict.py --model model.joblib --input data/hidden_test.csv \\
        --output predictions.csv

The output has one ``target`` column, one row per input row, in input order.
"""

import argparse
import sys

import joblib
import pandas as pd

from model import TARGET, load_features


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, predict and write the CSV. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Predict with a trained model.")
    parser.add_argument("--model", default="model.joblib", help="trained model")
    parser.add_argument(
        "--input", default="data/hidden_test.csv", help="CSV with the 53 features"
    )
    parser.add_argument("--output", default="predictions.csv", help="output CSV")
    args = parser.parse_args(argv)

    try:
        model = joblib.load(args.model)
        features = load_features(args.input)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    pd.DataFrame({TARGET: model.predict(features)}).to_csv(args.output, index=False)
    print(f"{len(features)} predictions written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
