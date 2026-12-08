# Task 1. Counting islands

## Solution

Cells are connected horizontally and vertically only: the second test case
(three diagonal ones -> 3 islands) rules out diagonal connections.

`count_islands` reads the map row by row and keeps only the previous row, as
runs of consecutive ones with a label each. Every new run counts as a new
island; every union of two different labels (union-find) subtracts one.
Time `O(M * N)`, extra memory `O(N)`. The map is streamed and never stored,
recursion is not used.

`count_islands_bfs` is a plain iterative BFS, kept as a reference for the
tests.

## Usage

Python 3.12+, no third-party packages.

```bash
printf '3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n' | python islands.py
# 2
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Assignment cases, tricky shapes (U-shapes, rings, nested islands, spirals,
corner-only contact), a long snake, a streamed 300 000-row map, and random maps
checked against the BFS and `scipy.ndimage.label`.

## Benchmark

`python benchmark.py` - random 1000 x 1000 map, half land:

| Method | Seconds | Peak memory, MiB |
|---|---:|---:|
| `count_islands` (row by row) | 0.12 | 0.08 |
| `count_islands_bfs` | 0.17 | 7.69 |
| `scipy.ndimage.label` (C) | 0.009 | 5.30 |
