"""Tests for the island counter.

Groups:

* the three cases from the assignment;
* hand-made tricky shapes, each aimed at a specific way a row-by-row
  algorithm (or a naive DFS) can fail;
* property tests on random maps: the streaming solution must agree with the
  BFS reference and with ``scipy.ndimage.label``, and the answer must not
  change when the map is flipped or transposed (a row-scan bug usually
  breaks this symmetry);
* input parsing and the command line.
"""

import io
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import ndimage

from islands import count_islands, count_islands_bfs, main, parse_rows, row_runs

SCRIPT = Path(__file__).resolve().parents[1] / "islands.py"


def grid(text: str) -> list[list[int]]:
    """Build a matrix from rows of ``0``/``1`` characters, one row per line."""
    return [[int(ch) for ch in line.strip()] for line in text.strip().splitlines()]


def both(matrix: list[list[int]]) -> int:
    """Count with both implementations, assert they agree, return the count."""
    streamed = count_islands(matrix)
    assert streamed == count_islands_bfs(matrix)
    return streamed


# --------------------------------------------------------------------------
# Assignment cases
# --------------------------------------------------------------------------

ASSIGNMENT_CASES = [
    ("3 3\n0 1 0\n0 0 0\n0 1 1\n", 2),
    ("3 4\n0 0 0 1\n0 0 1 0\n0 1 0 0\n", 3),
    ("3 4\n0 0 0 1\n0 0 1 1\n0 1 0 1\n", 2),
]


@pytest.mark.parametrize(("text", "expected"), ASSIGNMENT_CASES)
def test_assignment_cases(text: str, expected: int) -> None:
    rows = list(parse_rows(io.StringIO(text)))
    assert both(rows) == expected


# --------------------------------------------------------------------------
# Tricky shapes
# --------------------------------------------------------------------------

TRICKY = {
    # Degenerate sizes.
    "single water": ("0", 0),
    "single land": ("1", 1),
    "one row alternating": ("1010101", 4),
    "one column alternating": ("1\n0\n1\n0\n1", 3),
    "all water": ("000\n000\n000", 0),
    "all land": ("111\n111\n111", 1),
    # Corner contact is not a connection (8- vs 4-connectivity trap).
    "main diagonal": ("1000\n0100\n0010\n0001", 4),
    "anti diagonal": ("0001\n0010\n0100\n1000", 4),
    "checkerboard 4x4": ("1010\n0101\n1010\n0101", 8),
    "x shape": ("101\n010\n101", 5),
    # Two arms that only meet further down: labels must be merged late.
    "u shape": ("101\n101\n111", 1),
    "deep u": ("1001\n1001\n1001\n1111", 1),
    # The reverse: one island splits and never rejoins - still one island.
    "n shape": ("111\n101\n101", 1),
    # One run below bridges many separate runs above.
    "comb teeth up": ("10101\n10101\n11111", 1),
    "comb teeth down": ("11111\n10101\n10101", 1),
    # Two runs above already belong to the same island; a run below that
    # touches both must not subtract twice.
    "ring": ("111\n101\n111", 1),
    "ring then bridge": ("11111\n10001\n10101\n11111", 1),
    # Lake inside an island, island inside the lake.
    "island in lake": ("11111\n10001\n10101\n10001\n11111", 2),
    "two rings nested": (
        "1111111\n1000001\n1011101\n1010101\n1011101\n1000001\n1111111",
        2,
    ),
    "two rings and a dot": (
        "111111111\n100000001\n101111101\n101000101\n101010101\n"
        "101000101\n101111101\n100000001\n111111111",
        3,
    ),
    # A staircase that touches only at corners vs one that overlaps.
    "staircase corners": ("1100\n0011\n1100\n0011", 4),
    "staircase overlap": ("1100\n0110\n0011\n0001", 1),
    # Islands that do or do not meet in the very last row.
    "near miss in last row": ("101\n101\n001", 2),
    "merge in last row": ("1001\n1001\n1111", 1),
    # Zigzag: the merge order makes labels point in alternating directions.
    "zigzag w": ("10101\n11111", 1),
    "zigzag m": ("11111\n10101", 1),
    "spiral": (
        "1111111\n0000001\n1111101\n1000101\n1011101\n1000001\n1111111",
        1,
    ),
    "frame touching all borders": ("1111\n1001\n1001\n1111", 1),
}


@pytest.mark.parametrize(("text", "expected"), TRICKY.values(), ids=TRICKY.keys())
def test_tricky_shapes(text: str, expected: int) -> None:
    assert both(grid(text)) == expected


def test_checkerboard_large() -> None:
    n = 51
    matrix = [[(r + c + 1) % 2 for c in range(n)] for r in range(n)]
    assert both(matrix) == (n * n + 1) // 2


def test_snake_does_not_hit_recursion_limit() -> None:
    """A boustrophedon snake: one island of ~45k cells along a single path.

    A recursive DFS needs one frame per cell here and crashes with
    RecursionError; both implementations must stay iterative.
    """
    n = 301
    matrix = [[0] * n for _ in range(n)]
    for r in range(0, n, 2):
        matrix[r] = [1] * n
    for r in range(1, n, 2):
        matrix[r][n - 1 if (r // 2) % 2 == 0 else 0] = 1
    assert both(matrix) == 1


def test_empty_matrix() -> None:
    assert count_islands([]) == 0
    assert count_islands_bfs([]) == 0
    assert count_islands([[], [], []]) == 0


def test_input_matrix_is_not_modified() -> None:
    matrix = grid("101\n111\n000")
    snapshot = [row[:] for row in matrix]
    both(matrix)
    assert matrix == snapshot


def test_streams_tall_map_from_generator() -> None:
    """A 300 000 x 2 map fed lazily: the count is right on a very tall map."""
    height = 300_000

    def rows():
        for r in range(height):
            yield (1, 0) if r % 3 != 2 else (0, 0)

    assert count_islands(rows()) == height // 3


def test_memory_does_not_grow_with_the_map() -> None:
    """Parsing and counting keep only a few rows, never the whole map.

    Stored as lists, this 20 000 x 50 map would take about 9 MB; reading it
    row by row must stay far below that.
    """
    height, width = 20_000, 50
    island_row = " ".join(["1", "0"] * (width // 2))
    water_row = " ".join(["0"] * width)
    lines = [island_row if r % 2 == 0 else water_row for r in range(height)]
    stream = io.StringIO(f"{height} {width}\n" + "\n".join(lines) + "\n")

    tracemalloc.start()
    try:
        islands = count_islands(parse_rows(stream))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert islands == height // 2 * width // 2
    assert peak < 1_000_000, f"peak memory {peak} bytes"


def test_rejects_ragged_rows() -> None:
    with pytest.raises(ValueError, match="row 1 has 2 cells"):
        count_islands([[1, 0, 1], [1, 0]])


def test_rejects_non_binary_values() -> None:
    with pytest.raises(ValueError, match="expected 0 or 1"):
        count_islands([[0, 2]])


def test_row_runs() -> None:
    assert row_runs([]) == []
    assert row_runs([0, 0]) == []
    assert row_runs([1]) == [(0, 0)]
    assert row_runs([1, 1, 0, 1, 0, 0, 1, 1, 1]) == [(0, 1), (3, 3), (6, 8)]


# --------------------------------------------------------------------------
# Property tests
# --------------------------------------------------------------------------

maps = st.integers(1, 12).flatmap(
    lambda h: st.integers(1, 12).flatmap(
        lambda w: st.lists(
            st.lists(st.integers(0, 1), min_size=w, max_size=w),
            min_size=h,
            max_size=h,
        )
    )
)


def scipy_count(matrix: list[list[int]]) -> int:
    """Independent oracle: SciPy's C implementation, 4-connectivity."""
    _, count = ndimage.label(
        np.array(matrix), structure=[[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    )
    return int(count)


@settings(max_examples=2000, deadline=None)
@given(maps)
def test_matches_bfs_and_scipy(matrix: list[list[int]]) -> None:
    expected = scipy_count(matrix)
    assert count_islands(matrix) == expected
    assert count_islands_bfs(matrix) == expected


@settings(max_examples=500, deadline=None)
@given(maps)
def test_invariant_under_flips_and_transpose(matrix: list[list[int]]) -> None:
    expected = count_islands(matrix)
    flipped_rows = matrix[::-1]
    flipped_cols = [row[::-1] for row in matrix]
    transposed = [list(col) for col in zip(*matrix, strict=True)]
    assert count_islands(flipped_rows) == expected
    assert count_islands(flipped_cols) == expected
    assert count_islands(transposed) == expected


def test_dense_random_maps_near_percolation() -> None:
    """Around 59% land islands become large and tangled: many late merges."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        matrix = (rng.random((80, 80)) < 0.59).astype(int).tolist()
        assert count_islands(matrix) == scipy_count(matrix)


# --------------------------------------------------------------------------
# Parsing and command line
# --------------------------------------------------------------------------


def test_parse_tolerates_blank_lines_crlf_and_extra_spaces() -> None:
    text = "\n3 3\r\n 0  1 0 \r\n\n0 0 0\r\n0 1 1\r\n\n"
    assert count_islands(parse_rows(io.StringIO(text))) == 2


@pytest.mark.parametrize("text", ["0 0\n", "3 0\n", "0 3\n", "3 0\n\n\n\n"])
def test_parse_zero_sizes(text: str) -> None:
    assert count_islands(parse_rows(io.StringIO(text))) == 0


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty input"),
        ("3\n", "bad header"),
        ("-1 3\n", "bad header"),
        ("a b\n", "bad header"),
        ("\u0663 \u0663\n", "bad header"),  # Arabic-Indic digits pass isdigit()
        ("\u00b2 2\n", "bad header"),  # superscript two passes isdigit() too
        ("1 2\n\u0661 0\n", "contains"),  # a Unicode "1" is not a valid cell
        ("2 2\n0 1\n", "expected 2 rows, got 1"),
        ("1 2\n0 1\n1 1\n", "extra line"),
        ("1 3\n0 1\n", "row 1 has 2 values"),
        ("1 2\n0 2\n", "contains '2'"),
        ("1 2\n0 x\n", "contains 'x'"),
        ("2 0\n1\n", "expected empty rows"),
    ],
)
def test_parse_rejects_bad_input(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        count_islands(parse_rows(io.StringIO(text)))


def test_main_prints_count() -> None:
    out = io.StringIO()
    assert main(io.StringIO(ASSIGNMENT_CASES[1][0]), out) == 0
    assert out.getvalue() == "3\n"


def test_main_reports_bad_input(capsys: pytest.CaptureFixture[str]) -> None:
    out = io.StringIO()
    assert main(io.StringIO("1 2\n0 5\n"), out) == 1
    assert out.getvalue() == ""
    assert "error:" in capsys.readouterr().err


def test_cli_end_to_end() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=ASSIGNMENT_CASES[2][0],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout == "2\n"
