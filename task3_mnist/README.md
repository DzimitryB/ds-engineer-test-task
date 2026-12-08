# Task 3. MNIST classifier, OOP

## Solution

```
mnist_classifier/
├── interface.py   # DigitClassificationInterface
├── models.py      # CNNModel, RandomForestModel, RandomModel
└── classifier.py  # DigitClassifier and the MODELS registry
```

- `DigitClassificationInterface[InputT]` (generic abstract base class):
  `predict(x: InputT) -> int` takes input in the model's own format;
  `prepare(image) -> InputT` builds that input from a `28 x 28 x 1` image;
  `train()` raises `NotImplementedError`. `InputT` lets a type checker verify
  each model's input type (`CNNModel` is
  `DigitClassificationInterface[torch.Tensor]`).
- `CNNModel` (PyTorch) takes a `28 x 28 x 1` tensor, `RandomForestModel`
  (scikit-learn) a flat array of 784 pixels, `RandomModel` the `10 x 10`
  centre crop.
- `DigitClassifier(algorithm)` with `cnn`, `rf` or `rand` takes a
  `28 x 28 x 1` image and returns an `int` for every algorithm.

Each model converts the image to its own input format in `prepare`, so
`DigitClassifier` has no model-specific code. A new model implements the
interface and is added to `MODELS` with one line.

Training is out of scope: by default the CNN has random weights and the
random forest is fitted on random noise (scikit-learn cannot predict with an
unfitted forest). Trained weights can be passed in:
`DigitClassifier("cnn", state_dict=...)`, `DigitClassifier("rf", forest=...)`.
Pixels reach the models as given, without rescaling (MNIST stores them as
0-255), so weights or a forest passed in must be trained on the same scale.

## Usage

Python 3.12+.

```bash
pip install -r requirements.txt
```

```python
import numpy as np
from mnist_classifier import DigitClassifier

image = np.zeros((28, 28, 1))
DigitClassifier("cnn").predict(image)  # -> int from 0 to 9
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
pyright mnist_classifier tests
```
