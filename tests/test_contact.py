"""Lines touch the nail flanks (pin_contact: tangent, docs/03 §3.1)."""

import cv2
import numpy as np
import pytest

from stringart.config import GeneratorConfig
from stringart.generator.darkness import render_brightness
from stringart.generator.export import build_sequence_file, render_preview
from stringart.generator.greedy import arrival, contact_radius, departure, solve_greedy
from stringart.generator.preprocess import PIN_MARGIN_PX, Target, circle_mask
from stringart.geometry.lines import raster_ends, tangent_endpoints
from stringart.geometry.pins import pin_positions_for_image

R, N = 64, 40


def _cfg(**kw: object) -> GeneratorConfig:
    base: dict[str, object] = {"num_pins": N, "resolution": R, "min_distance": 5, "max_lines": 120}
    base.update(kw)
    return GeneratorConfig(**base)


def _target() -> Target:
    rng = np.random.default_rng(2)
    d = cv2.GaussianBlur(rng.random((R, R)).astype(np.float32), (0, 0), 4)
    d = (d - d.min()) / (d.max() - d.min())
    mask = circle_mask(R)
    return Target(np.where(mask, d, 0).astype(np.float32), mask.astype(np.float32), mask, (0, 0, R))


def test_pin_radius_from_board() -> None:
    cfg = _cfg(board={"diameter_mm": 500, "pin_diameter_mm": 1.5})
    assert cfg.pin_contact == "tangent"
    assert cfg.pin_radius_px(300.0) == pytest.approx(1.5 / 500 * 300)
    assert _cfg(pin_contact="center").pin_radius_px(300.0) == 0.0
    assert contact_radius(cfg) == pytest.approx(1.5 / 500 * (R / 2 - PIN_MARGIN_PX))
    assert contact_radius(cfg, 4 * R) == pytest.approx(4 * contact_radius(cfg))


def test_radius_zero_reproduces_pin_centres() -> None:
    xy = pin_positions_for_image(N, R)
    seq = [0, 17, 3, 25, 9, 31]
    ends = raster_ends(xy, np.array(seq), 0.0)
    assert np.array_equal(ends[0], [*xy[0], *xy[17]])
    assert np.array_equal(ends[1], [*xy[3], *xy[17]])  # lower pin index first, like chord()
    centre = render_brightness(xy, seq, R, 0.3)
    assert np.array_equal(render_brightness(xy, seq, R, 0.3, 0.0), centre)
    assert not np.allclose(render_brightness(xy, seq, R, 0.3, 1.5), centre)


def test_greedy_contact_points_follow_the_shared_rule() -> None:
    xy = pin_positions_for_image(N, R)
    path = [2, 21, 8]
    ends = tangent_endpoints(xy[path], 1.5)
    np.testing.assert_allclose(arrival(xy, 2, 21, 8, 1.5), ends[0, 2:4])
    np.testing.assert_allclose(departure(xy, 2, 21, 8, 1.5), ends[1, 0:2])
    assert departure(xy, -1, 2, 21, 1.5) == tuple(xy[2])  # first line leaves the pin centre
    off = np.hypot(*(np.asarray(arrival(xy, 2, 21, 8, 1.5)) - xy[21]))
    assert off == pytest.approx(1.5)


def test_greedy_canvas_uses_contact_geometry() -> None:
    cfg = _cfg()
    res = solve_greedy(_target(), cfg)
    xy = pin_positions_for_image(N, R, cfg.board.pin_numbering, PIN_MARGIN_PX)
    r = contact_radius(cfg)
    np.testing.assert_allclose(res.brightness, render_brightness(xy, res.sequence, R, cfg.thread_opacity, r))
    assert r > 0
    assert solve_greedy(_target(), _cfg(pin_contact="center")).sequence != res.sequence


def test_preview_and_params_record_the_contact() -> None:
    cfg = _cfg()
    res = solve_greedy(_target(), cfg)
    args = (res.sequence, N, cfg.board.pin_numbering, cfg.thread_opacity, R, "#000000", "#ffffff", 2 * R)
    assert not np.array_equal(render_preview(*args), render_preview(*args, contact_radius(cfg)))
    doc = build_sequence_file(cfg, res)
    assert doc.algorithm.params["pin_contact"] == "tangent"
