"""Task 5.3: binarization and add / drop / swap local search on the exact multiplicative model."""

import cv2
import numpy as np
import pytest

from stringart.config import GeneratorConfig
from stringart.generator.greedy import solve_greedy, weighted_error
from stringart.generator.linear import log_target, matrix_for_config, solve_relaxed
from stringart.generator.preprocess import Target, circle_mask
from stringart.generator.refine import _Canvas, binarize, line_error, refine, refine_sequence

R, N = 64, 40


def _cfg(**kw: object) -> GeneratorConfig:
    base: dict[str, object] = {"num_pins": N, "resolution": R, "min_distance": 5, "max_lines": 150}
    base.update(kw)
    return GeneratorConfig(**base)


@pytest.fixture(scope="module")
def target() -> Target:
    rng = np.random.default_rng(0)
    d = cv2.GaussianBlur(rng.random((R, R)).astype(np.float32), (0, 0), 4)
    d = (d - d.min()) / (d.max() - d.min())
    mask = circle_mask(R)
    return Target(np.where(mask, d, 0).astype(np.float32), mask.astype(np.float32), mask, (0, 0, R))


@pytest.fixture(scope="module")
def lm(target):
    return matrix_for_config(_cfg(), target)


def _dw(target: Target) -> tuple[np.ndarray, np.ndarray]:
    return target.darkness.astype(np.float64).ravel(), target.importance.astype(np.float64).ravel()


def test_move_deltas_are_exact(lm, target) -> None:
    d, w = _dw(target)
    rng = np.random.default_rng(1)
    x = (rng.random(lm.num_lines) < 0.1).astype(np.int64)
    c = _Canvas(lm, x, d, w)
    assert c.error == pytest.approx(line_error(lm, x, d, w), rel=1e-12)
    for col in rng.choice(lm.num_lines, 20, replace=False):
        sign = -1.0 if x[col] else 1.0
        y = x.copy()
        y[col] += int(sign)
        expect = line_error(lm, y, d, w) - c.error
        assert c.delta(int(col), sign) == pytest.approx(expect, rel=1e-9, abs=1e-12)
    cols = np.flatnonzero(x)
    par = c.deltas(cols, -1.0)
    assert np.allclose(par, [c.delta(int(k), -1.0) for k in cols], rtol=1e-12, atol=0)


def test_binarize_picks_the_best_prefix(lm, target) -> None:
    d, w = _dw(target)
    rel = solve_relaxed(lm, log_target(target.darkness), w, max_iter=200)
    x = binarize(lm, rel.x, d, w, max_lines=150)
    k = int(x.sum())
    assert 0 < k <= 150 and set(np.unique(x)) <= {0, 1}
    order = np.argsort(-rel.x, kind="stable")
    assert np.array_equal(np.flatnonzero(x), np.sort(order[:k]))  # top-k by x
    errs = []
    for kk in (k // 2, k, min(k + 10, 150)):
        y = np.zeros(lm.num_lines)
        y[order[:kk]] = 1
        errs.append(line_error(lm, y, d, w))
    assert errs[1] <= min(errs) + 1e-9


def test_refine_never_increases_error_and_reaches_a_local_optimum(lm, target) -> None:
    d, w = _dw(target)
    rng = np.random.default_rng(2)
    x0 = np.zeros(lm.num_lines, dtype=np.int64)
    x0[rng.choice(lm.num_lines, 120, replace=False)] = 1
    res = refine(lm, x0, d, w, max_lines=150, max_rounds=50, swap_candidates=10**6, swap_pool=10**6)
    e = np.asarray(res.errors)
    assert np.all(np.diff(e) <= 1e-9 * e[0])
    assert e[-1] < 0.9 * e[0]
    assert res.stop_reason == "converged"
    assert res.num_lines <= 150 and set(np.unique(res.x)) <= {0, 1}
    assert line_error(lm, res.x, d, w) == pytest.approx(e[-1], rel=1e-9)
    # local optimum: no single drop helps, and no add helps while below the budget
    c = _Canvas(lm, res.x, d, w)
    tol = 1e-9 * c.error
    assert c.deltas(np.flatnonzero(res.x == 1), -1.0).min() >= -tol
    if res.num_lines < 150:
        assert c.deltas(np.flatnonzero(res.x == 0), 1.0).min() >= -tol
    assert res.added + res.removed + res.swapped > 0


def test_refine_greedy_output(target) -> None:
    cfg = _cfg(pin_contact="center")  # the line matrix models lines between pin centres
    g = solve_greedy(target, cfg)
    lm = matrix_for_config(cfg, target)
    d, w = _dw(target)
    res = refine_sequence(lm, np.asarray(g.sequence), d, w, max_rounds=10)
    assert res.errors[0] == pytest.approx(weighted_error(target, g.brightness), rel=1e-6)
    assert res.errors[-1] <= res.errors[0]
    assert res.errors[-1] < 0.99 * res.errors[0]
    assert res.num_lines <= g.num_lines


def test_budgets_and_validation(lm, target) -> None:
    d, w = _dw(target)
    x0 = np.zeros(lm.num_lines, dtype=np.int64)
    x0[:5] = 1
    res = refine(lm, x0, d, w, max_lines=5, time_budget_s=0.0)
    assert res.stop_reason == "time_budget" and res.rounds == 0
    assert np.array_equal(res.x, x0) and res.errors == [pytest.approx(line_error(lm, x0, d, w))]
    res = refine(lm, x0, d, w, max_lines=5, max_rounds=1)
    assert res.rounds == 1 and res.num_lines <= 5
    seen: list[int] = []
    refine(lm, x0, d, w, max_lines=40, max_rounds=3, callback=lambda k, e: seen.append(k))
    assert seen and seen == list(range(1, len(seen) + 1))
    with pytest.raises(ValueError, match="max_lines"):
        refine(lm, x0, d, w, max_lines=4)
    with pytest.raises(ValueError, match="pixels"):
        refine(lm, x0, d[:10], w, max_lines=5)
