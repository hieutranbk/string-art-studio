import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from stringart.config import TimingConfig
from stringart.render.timeline import (
    PHASE_HOLD,
    PHASE_INTRO,
    PHASE_OUTRO,
    Timeline,
    build_timeline,
    line_durations,
    write_markers,
)


def _cfg(**kw: object) -> TimingConfig:
    return TimingConfig.model_validate(kw)


def _check_invariants(tl: Timeline, k: int) -> None:
    assert tl.committed[-1] == k  # every line is strung by the last frame
    assert (np.diff(tl.committed) >= 0).all()  # append-only
    assert tl.committed[0] == 0 or tl.intro_s == 0
    assert ((tl.progress >= 0) & (tl.progress <= 1)).all()
    assert len(tl.line_durations) == k and (tl.line_durations > 0).all()
    assert np.all(tl.line_end >= tl.line_start)
    assert tl.draw_end_s <= (tl.n_frames - 1) / tl.fps + 1e-9


def test_target_duration_reference_video() -> None:
    cfg = _cfg(target_duration_s=24, intro_s=2, outro_s=3)  # ramp defaults, like docs/07
    tl = build_timeline(4000, cfg, 30)
    _check_invariants(tl, 4000)
    assert tl.n_frames == 720 and tl.duration_s == pytest.approx(24.0)
    assert (tl.committed[: int(2 * 30)] == 0).all()  # intro
    assert (tl.phase[:60] == PHASE_INTRO).all() and tl.phase[-1] == PHASE_OUTRO
    outro = tl.phase == PHASE_OUTRO
    assert (tl.committed[outro] == 4000).all()
    assert outro.sum() == pytest.approx(3 * 30, abs=1)  # outro length +-1 frame
    # ramp: first 12 lines take 0.25 s each, then speed up to the cruise speed
    np.testing.assert_allclose(tl.line_durations[:12], 0.25, rtol=1e-6)
    assert tl.line_durations[2000] == pytest.approx(1 / tl.cruise_lines_per_second)
    assert tl.cruise_lines_per_second > 150
    assert np.all(np.diff(tl.line_durations[12:600]) <= 1e-12)  # accelerating
    assert np.all(np.diff(tl.line_durations[-5:]) > 0)  # decelerating at the end
    assert tl.line_durations[-1] == pytest.approx(0.25)
    # acceleration lasts ~accel_portion of the drawing time
    accel = (tl.line_durations[12:-5] > 1 / tl.cruise_lines_per_second + 1e-12).sum()
    t_accel = tl.line_durations[12 : 12 + accel].sum()
    assert t_accel == pytest.approx(0.15 * (24 - 5 - 1 / 30), rel=0.05)


@pytest.mark.parametrize("fps", [15, 24, 30, 60])
@pytest.mark.parametrize("profile", ["constant", "ramp"])
def test_target_duration_exact_frames(fps: int, profile: str) -> None:
    cfg = _cfg(target_duration_s=17.3, intro_s=1.2, outro_s=2.0, speed_profile=profile)
    tl = build_timeline(2345, cfg, fps)
    _check_invariants(tl, 2345)
    assert tl.n_frames == round(17.3 * fps)
    assert abs(tl.duration_s - 17.3) <= 1 / fps


def test_lines_per_second_constant_and_ramp() -> None:
    tl = build_timeline(300, _cfg(mode="lines_per_second", lines_per_second=15, speed_profile="constant",
                                  intro_s=1, outro_s=2), 30)  # fmt: skip
    _check_invariants(tl, 300)
    assert tl.draw_end_s == pytest.approx(1 + 300 / 15)
    assert abs(tl.duration_s - (1 + 20 + 2)) <= 1 / 30
    ramp = build_timeline(300, _cfg(mode="lines_per_second", lines_per_second=15, intro_s=0, outro_s=0), 30)
    _check_invariants(ramp, 300)
    assert ramp.cruise_lines_per_second == 15
    assert ramp.draw_end_s > 300 / 15  # slow lines add time


def test_realtime_mode() -> None:
    tl = build_timeline(40, _cfg(mode="realtime", intro_s=0, outro_s=0), 30)
    _check_invariants(tl, 40)
    np.testing.assert_allclose(tl.line_durations, 1.5)
    assert abs(tl.duration_s - 60) <= 1 / 30


def test_holds() -> None:
    holds = [{"at_progress": 0.5, "seconds": 2.0}, {"at_progress": 1.0, "seconds": 1.0}]
    cfg = _cfg(target_duration_s=20, intro_s=1, outro_s=1, speed_profile="constant", holds=holds)
    tl = build_timeline(1000, cfg, 30)
    _check_invariants(tl, 1000)
    assert tl.n_frames == 600
    held = tl.phase == PHASE_HOLD
    assert held.sum() == pytest.approx(3 * 30, abs=2)
    mid = [h for h in tl.holds if h.after_lines == 500][0]
    frames = np.nonzero(
        (np.arange(tl.n_frames) / 30 >= mid.start_s) & (np.arange(tl.n_frames) / 30 < mid.start_s + 2)
    )[0]
    assert (tl.committed[frames] == 500).all() and (tl.progress[frames] == 0).all()
    assert tl.line_start[500] == pytest.approx(tl.line_end[499] + 2.0)
    # drawing time shrinks by the holds: 20 - 1 - 1 - 3 = 15 s (minus the last frame)
    assert tl.line_durations.sum() == pytest.approx(15 - 1 / 30)


def test_custom_curve() -> None:
    cfg = _cfg(mode="lines_per_second", lines_per_second=100, speed_profile="custom",
               custom_curve=[[0, 0.1], [0.5, 1.0], [1, 1.0]], intro_s=0, outro_s=0)  # fmt: skip
    d = line_durations(1000, cfg, 100)
    assert d[-1] == pytest.approx(1 / 100) and d[0] > 5 * d[-1]
    _check_invariants(build_timeline(1000, cfg, 30), 1000)
    with pytest.raises(ValidationError, match="custom_curve"):
        _cfg(speed_profile="custom", custom_curve=[[0, 1]])
    with pytest.raises(ValidationError, match="span"):
        _cfg(speed_profile="custom", custom_curve=[[0.2, 1], [1, 1]])


def test_too_short_target() -> None:
    with pytest.raises(ValueError, match="no time to draw"):
        build_timeline(100, _cfg(target_duration_s=4, intro_s=2, outro_s=3), 30)
    with pytest.warns(UserWarning, match="slow ramp"):
        slow = {"slow_seconds_per_line": 1.0}
        tl = build_timeline(100, _cfg(target_duration_s=8, intro_s=1, outro_s=1, ramp=slow), 30)  # 12 s > 6 s
    _check_invariants(tl, 100)


def test_zero_and_single_line() -> None:
    tl0 = build_timeline(0, _cfg(target_duration_s=3), 30)
    assert tl0.n_frames == 90 and (tl0.committed == 0).all()
    tl1 = build_timeline(1, _cfg(mode="lines_per_second", lines_per_second=10, intro_s=0, outro_s=0), 30)
    _check_invariants(tl1, 1)


def test_random_configs_property() -> None:
    rng = np.random.default_rng(0)
    for _ in range(60):
        k = int(rng.integers(1, 6000))
        fps = float(rng.choice([12, 15, 24, 25, 30, 50, 60]))
        mode = str(rng.choice(["target_duration", "lines_per_second"]))
        holds = [{"at_progress": float(rng.random()), "seconds": float(rng.uniform(0.1, 2))}
                 for _ in range(int(rng.integers(0, 3)))]  # fmt: skip
        cfg = _cfg(mode=mode, target_duration_s=float(rng.uniform(25, 90)), intro_s=float(rng.uniform(0, 3)),
                   outro_s=float(rng.uniform(0, 4)), lines_per_second=float(rng.uniform(5, 400)),
                   speed_profile=str(rng.choice(["constant", "ramp"])), holds=holds)  # fmt: skip
        tl = build_timeline(k, cfg, fps)
        _check_invariants(tl, k)
        nominal = cfg.target_duration_s if mode == "target_duration" else tl.draw_end_s + cfg.outro_s
        assert abs(tl.duration_s - nominal) <= 1 / fps + 1e-9
        assert int(np.diff(np.concatenate([[0], tl.committed])).sum()) == k


def test_markers(tmp_path: Path) -> None:
    tl = build_timeline(4000, _cfg(target_duration_s=24, holds=[{"at_progress": 0.5, "seconds": 1}]), 30)
    path = write_markers(tl, tmp_path / "m" / "markers.json")
    m = json.loads(path.read_text(encoding="utf-8"))
    times = [m["progress"][p]["time_s"] for p in ("25%", "50%", "75%", "100%")]
    assert times == sorted(times) and times[-1] == pytest.approx(tl.draw_end_s, abs=1e-3)
    f50 = m["progress"]["50%"]["frame"]
    assert tl.committed[f50] >= 2000 and tl.committed[f50 - 1] < 2000
    assert m["n_frames"] == 720 and m["holds"][0]["after_lines"] == 2000
    assert math.isclose(m["duration_s"], 24.0)
