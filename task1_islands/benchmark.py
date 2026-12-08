"""Compare speed and peak memory of the island counters on random maps.

Usage::

    python benchmark.py [--size 1000] [--density 0.5] [--seed 0]

Needs numpy and scipy (``requirements-dev.txt``). Memory is the peak of
Python allocations measured by ``tracemalloc`` while counting, with the map
fed row by row from a generator for the streaming solution and as a full
matrix for the others.
"""

import argparse
import time
import tracemalloc
from collections.abc import Callable, Iterator

import numpy as np
from scipy import ndimage

from islands import count_islands, count_islands_bfs

FOUR = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]


def measure(func: Callable[[], int]) -> tuple[int, float, float]:
    """Return ``func``'s result, its run time in seconds and peak MiB.

    Time and memory come from two separate runs, because ``tracemalloc``
    slows Python code down several times and would distort the timing.
    """
    start = time.perf_counter()
    result = func()
    elapsed = time.perf_counter() - start
    tracemalloc.start()
    func()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed, peak / 2**20


def main() -> None:
    """Parse arguments, run the three counters and print a table."""
    parser = argparse.ArgumentParser(description="Benchmark the island counters.")
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--density", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    size, density = args.size, args.density

    def stream_rows() -> Iterator[list[int]]:
        # Rows are generated on the fly: the full map never exists in memory.
        row_rng = np.random.default_rng(args.seed)
        for _ in range(size):
            yield (row_rng.random(size) < density).astype(int).tolist()

    matrix = (rng.random((size, size)) < density).astype(int)
    as_lists = matrix.tolist()

    rows = [
        ("row-by-row (streamed)", lambda: count_islands(stream_rows())),
        ("BFS (full matrix)", lambda: count_islands_bfs(as_lists)),
        ("scipy.ndimage.label", lambda: ndimage.label(matrix, structure=FOUR)[1]),
    ]
    print(f"map {size}x{size}, land density {density}, seed {args.seed}")
    print(f"{'method':<24}{'islands':>9}{'seconds':>10}{'peak MiB':>10}")
    for name, func in rows:
        result, seconds, mib = measure(func)
        print(f"{name:<24}{int(result):>9}{seconds:>10.3f}{mib:>10.2f}")


if __name__ == "__main__":
    main()
