import math
import time
from pathlib import Path

import numpy as np
import pytest
from numba import njit

from stringart.geometry.lines import (
    COV_MAX,
    LineCache,
    build_line_cache,
    chord,
    chord_pixels,
    line_pixels,
    load_or_build_line_cache,
    max_line_pixels,
    num_pairs,
    pair_index,
)
from stringart.geometry.pins import pin_positions_for_image

R = 96


def _as_dict(idx: np.ndarray, cov: np.ndarray) -> dict[int, float]:
    return {int(i): float(c) for i, c in zip(idx, cov, strict=True)}


@pytest.mark.parametrize("deg", [0, 7, 22.5, 30, 45, 60, 89, 90, 135, 200, 271, 333])
def test_total_coverage_equals_length(deg: float) -> None:
    c = (R - 1) / 2
    r = R / 2 - 1.3
    t = math.radians(deg)
    x0, y0 = c + r * math.cos(t), c - r * math.sin(t)
    x1, y1 = c - r * math.cos(t), c + r * math.sin(t)
    _, cov = line_pixels(x0, y0, x1, y1, R)
    length = math.hypot(x1 - x0, y1 - y0)
    assert abs(cov.sum() - length) / length < 0.02


def test_all_pin_chords_length_and_bounds() -> None:
    n = 60
    xy = pin_positions_for_image(n, R)
    for i in range(n):
        for j in range(i + 1, n, 7):
            idx, cov = chord_pixels(xy, i, j, R)
            length = float(np.hypot(*(xy[j] - xy[i])))
            assert abs(cov.sum() - length) / length < 0.02
            assert idx.min() >= 0 and idx.max() < R * R
            assert len(np.unique(idx)) == len(idx)
            assert cov.min() > 0 and cov.max() <= COV_MAX + 1e-6


def test_symmetric() -> None:
    a = line_pixels(3.2, 10.7, 80.4, 55.1, R)
    b = line_pixels(80.4, 55.1, 3.2, 10.7, R)
    assert _as_dict(*a) == pytest.approx(_as_dict(*b))
    xy = pin_positions_for_image(50, R)
    ij, ji = chord_pixels(xy, 4, 31, R), chord_pixels(xy, 31, 4, R)
    np.testing.assert_array_equal(ij[0], ji[0])
    np.testing.assert_array_equal(ij[1], ji[1])


def test_horizontal_line_on_pixel_centers() -> None:
    idx, cov = line_pixels(10.0, 20.0, 30.0, 20.0, R)
    img = np.zeros(R * R)
    img[idx] = cov
    img = img.reshape(R, R)
    np.testing.assert_allclose(img[20, 11:30], 1.0)  # interior: full coverage, single row
    assert img[20, 10] == pytest.approx(0.5) and img[20, 30] == pytest.approx(0.5)  # half end columns
    assert img.sum() == pytest.approx(20.0)
    assert img[19].sum() == 0 and img[21].sum() == 0


def test_vertical_line_between_pixel_centers() -> None:
    idx, cov = line_pixels(40.5, 5.0, 40.5, 50.0, R)
    img = np.zeros(R * R)
    img[idx] = cov
    img = img.reshape(R, R)
    np.testing.assert_allclose(img[6:50, 40], 0.5)
    np.testing.assert_allclose(img[6:50, 41], 0.5)
    assert img.sum() == pytest.approx(45.0)


def test_diagonal_through_centers_has_sqrt2_coverage() -> None:
    idx, cov = line_pixels(10.0, 10.0, 40.0, 40.0, R)
    img = np.zeros(R * R)
    img[idx] = cov
    img = img.reshape(R, R)
    np.testing.assert_allclose(np.diag(img)[11:40], math.sqrt(2), rtol=1e-6)


def test_clipping_and_degenerate() -> None:
    idx, cov = line_pixels(-20.0, 30.0, R + 20.0, 30.0, R)
    assert idx.min() >= 0 and idx.max() < R * R
    assert cov.sum() == pytest.approx(R, abs=1.0)
    idx, cov = line_pixels(12.3, 12.3, 12.3, 12.3, R)
    assert len(idx) == 0
    idx, cov = line_pixels(12.1, 12.0, 12.3, 12.05, R)  # shorter than one pixel
    assert cov.sum() == pytest.approx(math.hypot(0.2, 0.05), rel=1e-5)


def test_pair_index_enumeration() -> None:
    n = 13
    seen = [pair_index(i, j, n) for i in range(n) for j in range(i + 1, n)]
    assert seen == list(range(num_pairs(n)))
    assert pair_index(7, 2, n) == pair_index(2, 7, n)


def test_csr_cache_matches_on_the_fly(tmp_path: Path) -> None:
    n = 40
    xy = pin_positions_for_image(n, R)
    cache = build_line_cache(xy, R)
    assert cache.offsets.shape == (num_pairs(n) + 1,)
    for i, j in [(0, 1), (0, 20), (5, 39), (17, 3), (38, 39)]:
        idx_c, cov_c = cache.get(i, j)
        idx_f, cov_f = chord_pixels(xy, i, j, R)
        np.testing.assert_array_equal(idx_c, idx_f)
        np.testing.assert_allclose(cov_c, cov_f, atol=COV_MAX / 255 / 2 + 1e-6)

    loaded = load_or_build_line_cache(xy, R, tmp_path)
    files = list(tmp_path.glob("lines_N40_R96_*.npz"))
    assert len(files) == 1
    reloaded = load_or_build_line_cache(xy, R, tmp_path)
    assert isinstance(reloaded, LineCache)
    for arr in ("offsets", "idx", "cov"):
        np.testing.assert_array_equal(getattr(reloaded, arr), getattr(loaded, arr))
    # different numbering -> different cache file
    load_or_build_line_cache(xy[::-1].copy(), R, tmp_path)
    assert len(list(tmp_path.glob("lines_N40_R96_*.npz"))) == 2


@njit(cache=True)
def _bench_loop(xy: np.ndarray, pairs: np.ndarray, resolution: int, idx: np.ndarray, cov: np.ndarray) -> int:
    total = 0
    for k in range(pairs.shape[0]):
        total += chord(xy, pairs[k, 0], pairs[k, 1], resolution, idx, cov)
    return total


def measure_chord_us(num_pins: int = 200, resolution: int = 600, count: int = 20000) -> float:
    """Mean time per chord (µs) for random pin pairs, Python call overhead excluded."""
    xy = pin_positions_for_image(num_pins, resolution)
    rng = np.random.default_rng(0)
    pairs = rng.integers(0, num_pins, size=(count, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    idx = np.empty(max_line_pixels(resolution), dtype=np.int64)
    cov = np.empty(max_line_pixels(resolution), dtype=np.float32)
    _bench_loop(xy, pairs[:10], resolution, idx, cov)  # compile
    best = math.inf
    for _ in range(5):
        t0 = time.perf_counter()
        _bench_loop(xy, pairs, resolution, idx, cov)
        best = min(best, time.perf_counter() - t0)
    return best / len(pairs) * 1e6


@pytest.mark.slow
def test_benchmark_chord_under_5us() -> None:
    us = measure_chord_us()
    print(f"chord N=200 R=600: {us:.3f} us/line")
    assert us < 5.0
