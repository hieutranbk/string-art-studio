"""Task 5.1: log-domain line matrix (docs/09 §0, §A)."""

import numpy as np
import pytest
import scipy.sparse as sp

from stringart.config import GeneratorConfig, PinNumbering
from stringart.generator.darkness import render_brightness
from stringart.generator.linear import (
    build_line_matrix,
    candidate_pairs,
    estimate_bytes,
    estimate_nnz,
    log_target,
    matrix_for_config,
)
from stringart.generator.preprocess import PIN_MARGIN_PX
from stringart.geometry.pins import pin_positions_for_image

R = 96
N = 60


def _pins(n: int = N, r: int = R) -> np.ndarray:
    return pin_positions_for_image(n, r, PinNumbering(), PIN_MARGIN_PX)


def _walk(n: int, steps: int, min_distance: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seq = [0]
    while len(seq) <= steps:
        nxt = int(rng.integers(n))
        d = abs(nxt - seq[-1])
        if min(d, n - d) >= min_distance:
            seq.append(nxt)
    return np.array(seq)


@pytest.mark.parametrize("alpha", [0.12, 0.35, 0.9])
def test_matrix_reproduces_the_shared_darkness_model(alpha: float) -> None:
    xy = _pins()
    lm = build_line_matrix(xy, candidate_pairs(N, 1), R, alpha)
    seq = _walk(N, 400, 1, seed=3)  # random walk: some lines repeat (x = 2, 3, ...)
    x = lm.counts_from_sequence(seq)
    assert x.max() >= 2
    ref = render_brightness(xy, seq, R, alpha)
    assert np.abs(lm.brightness(x) - ref).max() < 1e-6


def test_matrix_structure() -> None:
    xy = _pins()
    pairs = candidate_pairs(N, 5)
    lm = build_line_matrix(xy, pairs, R, 0.2)
    m = lm.matrix
    assert isinstance(m, sp.csc_array) and m.shape == (R * R, len(pairs))
    assert m.dtype == np.float32 and m.indices.dtype == np.int32
    assert m.has_sorted_indices and np.all(m.data > 0)
    for k in (0, len(pairs) // 2, len(pairs) - 1):  # each column = its chord, each pixel once
        rows = m.indices[m.indptr[k] : m.indptr[k + 1]]
        assert len(rows) == len(np.unique(rows)) > 0
    assert lm.column_of(*pairs[7]) == 7 and lm.column_of(pairs[7][1], pairs[7][0]) == 7
    assert lm.column_of(0, 1) == -1  # closer than min_distance
    with pytest.raises(ValueError, match="not a candidate"):
        lm.counts_from_sequence(np.array([0, 1]))
    assert lm.nbytes == m.data.nbytes + m.indices.nbytes + m.indptr.nbytes


def test_candidates() -> None:
    all_pairs = candidate_pairs(10, 1)
    assert len(all_pairs) == 45 and np.all(all_pairs[:, 0] < all_pairs[:, 1])
    near = candidate_pairs(10, 3)
    ring = np.minimum(near[:, 1] - near[:, 0], 10 - (near[:, 1] - near[:, 0]))
    assert ring.min() >= 3 and len(near) == 10 * (5 - 2) - 5  # 10 pins: distances 3, 4 (x10) + 5 (x5)
    sub = candidate_pairs(200, 15, max_candidates=1000, seed=7)
    assert len(sub) == 1000 and np.array_equal(sub, candidate_pairs(200, 15, 1000, seed=7))
    assert not np.array_equal(sub, candidate_pairs(200, 15, 1000, seed=8))
    inc = candidate_pairs(10, 1, include=np.array([[3, 1], [1, 3], [2, 9]]))
    assert inc.tolist() == [[1, 3], [2, 9]]
    with pytest.raises(ValueError):
        candidate_pairs(10, 1, include=np.array([[4, 4]]))


def test_memory_estimate_and_limit() -> None:
    xy = _pins()
    pairs = candidate_pairs(N, 3)
    lm = build_line_matrix(xy, pairs, R, 0.2)
    est = estimate_nnz(xy, pairs)
    assert abs(est - lm.nnz) / lm.nnz < 0.1  # the analytic estimate is close
    assert estimate_bytes(lm.nnz, len(pairs)) == lm.nbytes
    with pytest.raises(MemoryError, match="memory_limit_mb"):
        build_line_matrix(xy, pairs, R, 0.2, memory_limit_mb=0.01)


def test_log_target_and_config() -> None:
    d = np.array([[0.0, 0.5], [0.999, 1.0]])
    t = log_target(d, eps=1e-3)
    assert t[0] == 0.0 and t[1] == pytest.approx(np.log(2)) and t[3] == pytest.approx(-np.log(1e-3))
    cfg = GeneratorConfig(num_pins=N, resolution=R, min_distance=6, linear={"max_candidates": 300})

    class _T:  # minimal Target stand-in
        resolution = R

    lm = matrix_for_config(cfg, _T())
    assert lm.num_lines == 300 and lm.alpha == pytest.approx(cfg.thread_opacity)
    assert np.allclose(lm.matrix @ np.zeros(300), 0.0)
