"""Count islands on a binary map.

An island is a group of ``1`` cells connected horizontally or vertically.
Cells that touch only at a corner belong to different islands: the second
test case of the assignment (three diagonal ones -> 3 islands) fixes this.

Two implementations are provided:

* :func:`count_islands` - the main solution. A single row-by-row pass that
  keeps only the previous row in memory, as runs of consecutive ones with a
  label each, and merges labels with a small union-find (the idea behind the
  Hoshen-Kopelman / two-pass connected-component labelling algorithms).
  Time ``O(M * N)``, extra memory ``O(N)``; the matrix is read as a stream and
  never stored or modified.
* :func:`count_islands_bfs` - a plain iterative breadth-first search over the
  whole matrix, kept as an independent reference for the tests.

Command line usage (input format from the assignment)::

    $ printf '3 3\\n0 1 0\\n0 0 0\\n0 1 1\\n' | python islands.py
    2
"""

import sys
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from typing import TextIO

type Run = tuple[int, int]
"""A run of consecutive ones in a row: ``(first_column, last_column)``."""


def row_runs(row: Sequence[int]) -> list[Run]:
    """Return the runs of consecutive ones in ``row``, left to right.

    >>> row_runs([1, 1, 0, 1, 0, 0, 1, 1, 1])
    [(0, 1), (3, 3), (6, 8)]
    """
    runs: list[Run] = []
    start = -1
    for col, cell in enumerate(row):
        if cell == 1:
            if start < 0:
                start = col
        elif start >= 0:
            runs.append((start, col - 1))
            start = -1
    if start >= 0:
        runs.append((start, len(row) - 1))
    return runs


def _find(parent: list[int], node: int) -> int:
    """Return the root of ``node``, halving the path on the way."""
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def count_islands(rows: Iterable[Sequence[int]]) -> int:
    """Count 4-connected islands of ones, reading the map one row at a time.

    ``rows`` can be any iterable, including a generator, so a map that does
    not fit in memory can be processed. Every row must have the same length
    and contain only ``0`` and ``1``.

    How the count stays correct: every new run of ones starts as a new
    island (``+1``). Each union that joins two *different* components means
    two islands counted so far are in fact one (``-1``). This covers both a
    run that continues an island from the row above and a run that bridges
    two islands which looked separate until now (a "U" shape).

    Between rows the labels are compacted, so the union-find never holds more
    than the runs of two rows: ``O(N)`` memory regardless of the map height.

    Raises:
        ValueError: if rows differ in length or contain a value other than
            ``0`` or ``1``.
    """
    width: int | None = None
    islands = 0
    # Runs of the previous row and the compact label (0..k-1) of each run.
    prev_runs: list[Run] = []
    prev_labels: list[int] = []
    prev_label_count = 0

    for row_index, row in enumerate(rows):
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"row {row_index} has {len(row)} cells, expected {width}")
        for cell in row:
            if cell != 0 and cell != 1:
                raise ValueError(f"row {row_index} contains {cell!r}, expected 0 or 1")

        runs = row_runs(row)
        # Nodes 0..prev_label_count-1 are the previous row's components,
        # nodes prev_label_count.. are this row's runs.
        parent = list(range(prev_label_count + len(runs)))
        islands += len(runs)

        # Two pointers over runs sorted by column: runs overlap when they
        # share at least one column (a diagonal touch is not an overlap).
        i = 0
        for j, (start, end) in enumerate(runs):
            node = prev_label_count + j
            while i < len(prev_runs) and prev_runs[i][1] < start:
                i += 1
            k = i
            while k < len(prev_runs) and prev_runs[k][0] <= end:
                a = _find(parent, node)
                b = _find(parent, prev_labels[k])
                if a != b:
                    parent[b] = a
                    islands -= 1
                k += 1

        # Compact this row's labels to 0..k-1 for the next iteration.
        compact: dict[int, int] = {}
        labels: list[int] = []
        for j in range(len(runs)):
            root = _find(parent, prev_label_count + j)
            labels.append(compact.setdefault(root, len(compact)))
        prev_runs, prev_labels, prev_label_count = runs, labels, len(compact)

    return islands


def count_islands_bfs(grid: Sequence[Sequence[int]]) -> int:
    """Count 4-connected islands with an iterative breadth-first search.

    Reference implementation for the tests: simple and obviously correct, but
    it keeps the whole matrix plus an ``M x N`` visited map in memory. It is
    iterative, so a long snake-shaped island cannot hit Python's recursion
    limit. The input is not modified.
    """
    height = len(grid)
    width = len(grid[0]) if height else 0
    seen = [[False] * width for _ in range(height)]
    islands = 0
    for r in range(height):
        for c in range(width):
            if grid[r][c] != 1 or seen[r][c]:
                continue
            islands += 1
            seen[r][c] = True
            queue = deque([(r, c)])
            while queue:
                y, x = queue.popleft()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and grid[ny][nx] == 1
                        and not seen[ny][nx]
                    ):
                        seen[ny][nx] = True
                        queue.append((ny, nx))
    return islands


def parse_rows(stream: TextIO) -> Iterator[list[int]]:
    """Parse the assignment's input format lazily, one matrix row at a time.

    The first non-blank line holds ``M N``; the next ``M`` non-blank lines
    hold ``N`` space-separated values each. Blank lines are skipped.

    Raises:
        ValueError: on a missing or malformed header, a row with the wrong
            number of values, a value other than ``0``/``1``, too few rows,
            or extra non-blank lines after the matrix.
    """
    lines = (line for line in stream if line.strip())
    header = next(lines, None)
    if header is None:
        raise ValueError("empty input: expected 'M N' on the first line")
    parts = header.split()
    # str.isdigit() alone is not enough in Python 3: it accepts any Unicode
    # digit, so '٣' (Arabic-Indic three) would pass and int() would read it.
    if len(parts) != 2 or not all(p.isascii() and p.isdigit() for p in parts):
        raise ValueError(f"bad header {header.strip()!r}: expected 'M N'")
    height, width = int(parts[0]), int(parts[1])

    def generate() -> Iterator[list[int]]:
        produced = 0
        if width > 0:
            for line in lines:
                if produced == height:
                    raise ValueError(
                        f"extra line after {height} rows: {line.strip()!r}"
                    )
                tokens = line.split()
                if len(tokens) != width:
                    raise ValueError(
                        f"row {produced + 1} has {len(tokens)} values, expected {width}"
                    )
                row = []
                for token in tokens:
                    if token not in ("0", "1"):
                        raise ValueError(
                            f"row {produced + 1} contains {token!r}, expected 0 or 1"
                        )
                    row.append(int(token))
                produced += 1
                yield row
            if produced < height:
                raise ValueError(f"expected {height} rows, got {produced}")
        else:
            # N == 0: rows are empty, the lines iterator already skips them.
            extra = next(lines, None)
            if extra is not None:
                raise ValueError(f"expected empty rows for N=0, got {extra.strip()!r}")

    return generate()


def main(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    """Read a map from ``stdin`` and print the number of islands.

    Returns the process exit code: ``0`` on success, ``1`` on invalid input
    (the reason goes to stderr).
    """
    # Resolve the streams at call time, not at import time, so a replaced
    # sys.stdin / sys.stdout (tests, redirection by a caller) is honoured.
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    try:
        stdout.write(f"{count_islands(parse_rows(stdin))}\n")
    except ValueError as error:
        sys.stderr.write(f"error: {error}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
