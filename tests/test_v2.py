"""Task 5.5: v2 pipelines (algorithm: linear, refine after greedy) and their integration."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from stringart.cli import app
from stringart.config import GeneratorConfig
from stringart.generator import generate_from_image
from stringart.generator.darkness import render_brightness
from stringart.generator.export import load_sequence_file
from stringart.generator.greedy import contact_radius, solve_greedy, weighted_error
from stringart.generator.linear import matrix_for_config
from stringart.generator.preprocess import PIN_MARGIN_PX, Target, circle_mask
from stringart.generator.refine import line_error, trim
from stringart.generator.v2 import V2_PROGRESS_TOTAL, refine_greedy, solve_linear
from stringart.geometry.pins import pin_positions_for_image
from stringart.ui import logic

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


def _check_thread(res, cfg: GeneratorConfig) -> None:
    seq = res.sequence
    assert 0 < res.num_lines <= cfg.max_lines
    for a, b in zip(seq[:-1], seq[1:], strict=True):
        assert min(abs(a - b), cfg.num_pins - abs(a - b)) >= cfg.min_distance
    xy = pin_positions_for_image(cfg.num_pins, cfg.resolution, cfg.board.pin_numbering, PIN_MARGIN_PX)
    b = render_brightness(xy, seq, cfg.resolution, cfg.thread_opacity, contact_radius(cfg))
    assert np.allclose(b, res.brightness, atol=1e-6)


def test_trim_removes_least_harmful_lines(target) -> None:
    cfg = _cfg()
    lm = matrix_for_config(cfg, target)
    d, w = target.darkness.astype(np.float64).ravel(), target.importance.astype(np.float64).ravel()
    rng = np.random.default_rng(3)
    x = np.zeros(lm.num_lines, dtype=np.int64)
    x[rng.choice(lm.num_lines, 100, replace=False)] = 1
    y = trim(lm, x, d, w, 80)
    assert y.sum() == 80 and np.all(y <= x) and x.sum() == 100
    rand = x.copy()
    rand[rng.choice(np.flatnonzero(x), 20, replace=False)] = 0
    assert line_error(lm, y, d, w) <= line_error(lm, rand, d, w)
    assert np.array_equal(trim(lm, x, d, w, 200), x)


def test_solve_linear_gives_one_thread_within_budget(target) -> None:
    cfg = _cfg()
    seen: list[tuple[int, int]] = []
    res = solve_linear(target, cfg, progress=lambda a, b: seen.append((a, b)))
    _check_thread(res, cfg)
    s = res.extra_stats
    assert {"bridges", "odd_pins", "error_binarized", "error_refined", "error_final", "phase_s"} <= set(s)
    assert s["error_refined"] <= s["error_binarized"]
    assert s["error_final"] == pytest.approx(weighted_error(target, res.brightness), rel=1e-5)
    assert seen[-1] == (V2_PROGRESS_TOTAL, V2_PROGRESS_TOTAL)
    assert all(b == V2_PROGRESS_TOTAL for _, b in seen)
    assert [a for a, _ in seen] == sorted(a for a, _ in seen)


def test_refine_greedy_keeps_line_count_and_lowers_error(target) -> None:
    cfg = _cfg(**{"refine": {"after_greedy": True}})
    g = solve_greedy(target, cfg)
    res = refine_greedy(target, cfg, g)
    _check_thread(res, cfg)
    assert res.num_lines <= g.num_lines
    assert res.extra_stats["error_final"] < res.extra_stats["error_greedy"]
    assert res.extra_stats["error_greedy"] == pytest.approx(weighted_error(target, g.brightness), rel=1e-5)


def _image(tmp_path: Path) -> Path:
    yy, xx = np.mgrid[0:80, 0:100]
    gray = (255 * np.clip(np.hypot(xx - 50, yy - 40) / 50, 0, 1)).astype(np.uint8)
    p = tmp_path / "face.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(p)
    return p


def test_generate_linear_writes_v2_document(tmp_path: Path) -> None:
    cfg = _cfg(algorithm="linear", max_lines=120)
    out = generate_from_image(_image(tmp_path), cfg, tmp_path / "o")
    doc = load_sequence_file(out.paths.json)
    assert doc.algorithm.name == "linear" and doc.algorithm.version == "2.0"
    assert "linear" in doc.algorithm.params and "refine" in doc.algorithm.params
    extra = doc.stats.model_extra
    assert extra["bridges"] >= 0 and "phase_s" in extra
    assert 0 < doc.stats.num_lines <= 120


def test_cli_algorithm_and_refine_options(tmp_path: Path) -> None:
    img = _image(tmp_path)
    cfg = tmp_path / "small.yaml"
    cfg.write_text("num_pins: 40\nmax_lines: 100\nmin_distance: 5\nresolution: 64\n", encoding="utf-8")
    for args, name, refined in ((["-a", "linear"], "linear", True), (["--refine"], "greedy", True)):
        out = tmp_path / name
        r = CliRunner().invoke(app, ["generate", str(img), "-c", str(cfg), "-o", str(out), *args])
        assert r.exit_code == 0, r.output
        assert "bridges" in r.output
        doc = load_sequence_file(out / "face.stringart.json")
        assert doc.algorithm.name == name and ("refine" in doc.algorithm.params) is refined
        assert doc.stats.num_lines <= 100


def test_ui_algorithm_choice_roundtrip() -> None:
    for key, label in logic.ALGORITHMS.items():
        cfg = logic.generator_config(logic.generator_presets()[0], algorithm=label)
        assert logic.algorithm_choice(cfg) == label
        assert logic.algorithm_overrides(key) == logic.algorithm_overrides(label)
    assert logic.algorithm_overrides(None) == {}
    with pytest.raises(ValueError):
        logic.algorithm_overrides("magic")
