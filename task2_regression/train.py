"""Train the model, report cross-validated RMSE and save it.

Usage::

    python train.py --data data/train.csv --model-out model.joblib
"""

import argparse
import sys

import joblib
import numpy as np
from sklearn.model_selection import KFold, cross_val_predict

from model import build_model, load_features, load_target, rmse


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, train, evaluate and save. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Train the regression model.")
    parser.add_argument("--data", default="data/train.csv", help="training CSV")
    parser.add_argument(
        "--model-out", default="model.joblib", help="where to save the model"
    )
    parser.add_argument("--folds", type=int, default=5, help="cross-validation folds")
    parser.add_argument("--seed", type=int, default=42, help="fold shuffling seed")
    args = parser.parse_args(argv)
    if args.folds < 2:
        parser.error("--folds must be at least 2")

    try:
        features = load_features(args.data)
        target = load_target(args.data)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.folds > len(target):
        print(
            f"error: --folds {args.folds} is more than {len(target)} rows",
            file=sys.stderr,
        )
        return 1

    folds = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    predicted = cross_val_predict(build_model(), features, target, cv=folds)
    fold_scores = [
        rmse(target.iloc[test], predicted[test]) for _, test in folds.split(features)
    ]
    print(
        f"{args.folds}-fold CV RMSE: {np.mean(fold_scores):.3g} "
        f"(per fold: {', '.join(f'{s:.3g}' for s in fold_scores)})"
    )
    baseline = rmse(target, np.full(len(target), target.mean()))
    print(f"baseline (predict the mean): {baseline:.3g}")

    model = build_model().fit(features, target)
    regression = model.named_steps["regression"]
    print(
        "learned: target = "
        f"{regression.coef_[0]:.6f} * f6^2 + {regression.coef_[1]:.6f} * f7 "
        f"+ {regression.intercept_:.2e}"
    )
    joblib.dump(model, args.model_out)
    print(f"model saved to {args.model_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
