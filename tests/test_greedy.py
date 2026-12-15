from pathlib import Path

import cv2
import numpy as np
import pytest

from stringart.config import GeneratorConfig
from stringart.generator.darkness import render_brightness
from stringart.generator.greedy import history_window, solve_greedy, weighted_error
from stringart.generator.preprocess import Target, circle_mask, preprocess
from stringart.geometry.pins import pin_positions_for_image, ring_distance

R = 64
N = 40


def _cfg(**kw: object) -> GeneratorConfig:
    base: dict[str, object] = {
        "num_pins": N,
        "resolution": R,
        "min_distance": 5,
        "max_lines": 200,
        "recent_pins_window": 4,
    }
    base.update(kw)
    return GeneratorConfig(**base)


def _target(d: np.ndarray) -> Target:
    res = d.shape[0]
    mask = circle_mask(res)
    return Target(
        darkness=np.where(mask, d, 0).astype(np.float32),
        importance=mask.astype(np.float32),
        mask=mask,
        crop=(0, 0, res),
    )


def _noise_target(res: int = R, seed: int = 0) -> Target:
    rng = np.random.default_rng(seed)
    d = cv2.GaussianBlur(rng.random((res, res)).astype(np.float32), (0, 0), 4)
    d = (d - d.min()) / (d.max() - d.min())
    return _target(d)


def test_black_diagonal_first_line_follows_it() -> None:
    img = np.full((R, R, 3), 255, dtype=np.uint8)
    cv2.line(img, (0, 0), (R - 1, R - 1), (0, 0, 0), 2, cv2.LINE_AA)
    cfg = _cfg(start_pin=5, preprocess={"clahe": False})
    # with start 270 deg ccw, pin 5 of 40 sits at 315 deg (bottom-right), pin 25 at 135 deg (top-left)
    res = solve_greedy(preprocess(img, cfg), cfg)
    assert res.sequence[:2] == [5, 25]


def test_single_chord_target_is_recovered_exactly() -> None:
    cfg = _cfg(start_pin=3, line_weight=120)
    xy = pin_positions_for_image(N, R)
    b = render_brightness(xy, [3, 21], R, cfg.thread_opacity)
    res = solve_greedy(_target(1.0 - b), cfg)
    assert res.sequence == [3, 21]
    assert res.stop_reason == "no_gain"
    np.testing.assert_allclose(res.brightness, b)


def test_white_image_stops_with_no_lines() -> None:
    cfg = _cfg(patience=10)
    res = solve_greedy(_target(np.zeros((R, R))), cfg)
    assert res.sequence == [cfg.start_pin]
    assert res.num_lines == 0 and res.stop_reason == "no_gain"
    assert (res.brightness == 1).all()


def test_constraints_min_distance_pairs_history() -> None:
    cfg = _cfg(max_lines=300, stop_when_no_gain=False)
    res = solve_greedy(_noise_target(), cfg)
    seq = res.sequence
    assert res.num_lines == 300 and res.stop_reason == "max_lines"
    pairs = set()
    for a, b in zip(seq[:-1], seq[1:], strict=True):
        assert ring_distance(a, b, N) >= cfg.min_distance
        pair = (min(a, b), max(a, b))
        assert pair not in pairs
        pairs.add(pair)
    w = history_window(cfg)
    assert w == 4
    for k in range(1, len(seq)):
        assert seq[k] not in seq[max(0, k - 1 - w) : k - 1]  # not a pin left in the last w steps


def test_gains_account_for_error_reduction_and_canvas_matches_renderer() -> None:
    target = _noise_target(seed=3)
    # exact gain bookkeeping holds for pin centres (tangent mode moves arrival ends afterwards)
    cfg = _cfg(max_lines=150, stop_when_no_gain=False, line_weight=90, pin_contact="center")
    res = solve_greedy(target, cfg)
    before = weighted_error(target, np.ones(R * R))
    after = weighted_error(target, res.brightness)
    assert res.gains.sum() == pytest.approx(before - after, rel=1e-9, abs=1e-9)
    xy = pin_positions_for_image(N, R)
    np.testing.assert_allclose(res.brightness, render_brightness(xy, res.sequence, R, cfg.thread_opacity))


def test_patience_trims_trailing_non_improving_lines() -> None:
    target = _noise_target(seed=5)
    res = solve_greedy(target, _cfg(max_lines=2000, patience=5))
    assert res.stop_reason in ("no_gain", "no_candidates")
    if res.stop_reason == "no_gain":
        assert res.gains[-1] > 0


def test_deterministic_and_seed_dependent_with_random_sample() -> None:
    target = _noise_target(seed=1)
    a = solve_greedy(target, _cfg(random_sample=8, seed=7)).sequence
    b = solve_greedy(target, _cfg(random_sample=8, seed=7)).sequence
    c = solve_greedy(target, _cfg(random_sample=8, seed=8)).sequence
    assert a == b
    assert a != c
    full = solve_greedy(target, _cfg()).sequence
    assert full == solve_greedy(target, _cfg()).sequence


def test_mean_mode_and_progress() -> None:
    calls: list[tuple[int, int]] = []
    res = solve_greedy(
        _noise_target(),
        _cfg(score_mode="mean"),
        progress=lambda i, n: calls.append((i, n)),
        progress_every=50,
    )
    assert res.num_lines > 0
    assert calls and calls[0] == (50, 200) and calls[-1][0] == res.num_lines


def test_errors() -> None:
    with pytest.raises(ValueError, match="resolution"):
        solve_greedy(_noise_target(32), _cfg())


@pytest.mark.slow
def test_benchmark_n200_4000_lines_under_10s(data_dir: Path) -> None:
    cfg = GeneratorConfig(stop_when_no_gain=False)  # defaults: N=200, 4000 lines, R=600
    solve_greedy(_noise_target(), _cfg(max_lines=5))  # JIT warm-up
    target = preprocess(data_dir / "astronaut.png", cfg)
    res = solve_greedy(target, cfg)
    print(f"greedy N=200 R=600 lines={res.num_lines}: {res.elapsed_s:.2f}s")
    assert res.num_lines == 4000
    assert res.elapsed_s <= 10.0


def test_two_phase_switches_from_sum_to_mean() -> None:
    target = _noise_target(seed=2)
    common = {"max_lines": 100, "stop_when_no_gain": False}
    two = solve_greedy(target, _cfg(score_mode="two_phase", two_phase_split=0.8, **common))
    plain = solve_greedy(target, _cfg(score_mode="sum", **common))
    assert two.num_lines == 100
    assert two.sequence[:81] == plain.sequence[:81]  # first 80 lines scored with sum
    assert two.sequence[81:] != plain.sequence[81:]
    # after the switch, scores are per-pixel-length (much smaller than summed gains)
    assert np.abs(two.gains[80:]).max() < np.abs(plain.gains[:80]).max()
