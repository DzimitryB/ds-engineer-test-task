# Task 2. Regression on tabular data

## Solution

The analysis in [`eda.ipynb`](eda.ipynb) shows that the target is fully
determined by two of the 53 features:

```
target = feature_6 ** 2 + feature_7
```

- Linear and rank correlations of every feature with the target are close
  to 0; mutual information singles out feature 6.
- Target against feature 6 is a parabola; what is left after subtracting
  `feature_6 ** 2` equals feature 7.
- Feature 8 repeats the sign of feature 6 (it is random where feature 6 is
  0), so it adds nothing; the other 50 features are noise.

The model is a linear regression on `feature_6 ** 2` and `feature_7`. It
learns coefficients `1.0` and `1.0` with zero intercept.

| Model (5-fold CV) | RMSE |
|---|---:|
| Mean of target | 28.9 |
| Linear regression, 53 raw features | 28.9 |
| LightGBM, 53 raw features | 0.021 |
| **Linear regression, `f6^2` and `f7`** | **1.4e-13** |

The final RMSE is floating-point rounding: the predictions are exact.

## Files

- `eda.ipynb` - exploratory data analysis and model comparison
- `model.py` - data loading, feature engineering and the model
- `train.py` - trains the model, prints the cross-validated RMSE, saves it
- `predict.py` - predicts the target for a CSV of features
- `predictions.csv` - predictions for `hidden_test.csv`, one `target` column
  in the order of the input rows

## Usage

Python 3.12+. Put `train.csv` and `hidden_test.csv` into `data/`.

The trained model is not stored in the repository: run `train.py` first, it
creates `model.joblib` for `predict.py`.

```bash
pip install -r requirements.txt
python train.py --data data/train.csv --model-out model.joblib
python predict.py --model model.joblib --input data/hidden_test.csv --output predictions.csv
```

To open the notebook, start Jupyter from this folder, so that it finds
`data/`:

```bash
jupyter lab eda.ipynb
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
