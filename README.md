# DS Engineer test task

Three tasks, one folder each. Every folder has its own README with the
solution, how to run it and how to test it.

| Task | Folder | In short |
|---|---|---|
| 1. Counting islands | [`task1_islands`](task1_islands) | Reads the map row by row, so it needs memory for one row only. |
| 2. Regression on tabular data | [`task2_regression`](task2_regression) | The notebook finds that the target is exactly `feature_6 ** 2 + feature_7`; predictions are in `predictions.csv`. |
| 3. MNIST classifier | [`task3_mnist`](task3_mnist) | One `DigitClassifier` with three interchangeable models: `cnn`, `rf`, `rand`. |

Python 3.12 or newer. The data files for task 2 are not in the repository
(`train.csv` is 75 MB): put them into `task2_regression/data/` to rerun it.
