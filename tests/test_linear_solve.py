"""Task 5.2: relaxed (box-constrained) least squares on the log-domain line matrix."""

import numpy as np
import pytest

from stringart.config import PinNumbering
from stringart.generator.linear import (
    _Op,
    build_line_matrix,
    candidate_pairs,
    lipschitz,
    log_target,
    lsmr_baseline,
    objective,
    solve_relaxed,
)
from stringart.generator.preprocess import PIN_MARGIN_PX
from stringart.geometry.pins import pin_positions_for_image

R, N = 64, 40


@pytest.fixture(scope="module")
def lm():
    xy = pin_positions_for_image(N, R, PinNumbering(), PIN_MARGIN_PX)
    return build_line_matrix(xy, candidate_pairs(N, 4), R, 0.25)


def _disk_weights(r: int = R) -> np.ndarray:
    yy, xx = np.mgrid[0:r, 0:r]
    return (np.hypot(xx - (r - 1) / 2, yy - (r - 1) / 2) < r / 2 - 2).astype(np.float64).ravel()


def _target(r: int = R) -> np.ndarray:
    yy, xx = np.mgrid[0:r, 0:r]
    d = 0.6 * np.exp(-((xx - 0.4 * r) ** 2 + (yy - 0.45 * r) ** 2) / (2 * (0.18 * r) ** 2))
    return log_target(d)


def test_kernels_match_scipy(lm) -> None:
    rng = np.random.default_rng(0)
    op = _Op(lm)
    x = rng.random(lm.num_lines) * (rng.random(lm.num_lines) < 0.3)
    r = rng.standard_normal(R * R)
    a = lm.matrix.astype(np.float64)
    assert np.allclose(op.mv(x), a @ x, rtol=1e-10, atol=1e-10)
    assert np.allclose(op.rmv(r), a.T @ r, rtol=1e-10, atol=1e-10)


def test_lipschitz_bounds_the_spectrum(lm) -> None:
    w = _disk_weights()
    a = lm.matrix.toarray().astype(np.float64)
    lam_max = np.linalg.eigvalsh(a.T @ (w[:, None] * a))[-1]
    L = lipschitz(lm, w)
    assert lam_max <= L <= 1.1 * lam_max


def test_relaxed_solve_is_monotone_feasible_and_beats_lsmr(lm) -> None:
    w, t = _disk_weights(), _target()
    res = solve_relaxed(lm, t, w, max_iter=400, tol=0.0)
    hist = res.objective
    assert np.all(np.diff(hist) <= 1e-12)  # never increases
    assert res.x.min() >= 0.0 and res.x.max() <= 1.0
    assert res.final == pytest.approx(objective(lm, res.x, t, w), rel=1e-9)
    _, f_lsmr = lsmr_baseline(lm, t, w)
    assert res.final <= 1.01 * f_lsmr
    long = solve_relaxed(lm, t, w, max_iter=3000, tol=0.0)
    assert res.final <= long.final * 1.001  # converged (the lines cannot reach this target exactly)
    assert res.final < 0.5 * hist[0]


def test_recovers_a_feasible_ground_truth(lm) -> None:
    rng = np.random.default_rng(3)
    x_true = rng.random(lm.num_lines) * (rng.random(lm.num_lines) < 0.1)
    t = _Op(lm).mv(x_true)
    w = np.ones(R * R)
    res = solve_relaxed(lm, t, w, max_iter=2000, tol=1e-12)
    assert res.final < 1e-4 * objective(lm, np.zeros(lm.num_lines), t, w)


def test_weights_and_upper_bound(lm) -> None:
    t = _target()
    w = _disk_weights()
    w_half = w.copy()
    w_half[: R * R // 2] = 0.0  # top half ignored
    a = solve_relaxed(lm, t, w, max_iter=50)
    b = solve_relaxed(lm, t, w_half, max_iter=50)
    assert not np.allclose(a.x, b.x)
    c = solve_relaxed(lm, t, w, max_iter=50, upper=0.25)
    assert c.x.max() <= 0.25
    seen = []
    early = solve_relaxed(lm, t, w, max_iter=500, tol=1e-2, callback=lambda k, f: seen.append((k, f)))
    assert early.iterations < 500 and len(seen) == early.iterations
    with pytest.raises(ValueError, match="pixels"):
        solve_relaxed(lm, t[:10], w)
