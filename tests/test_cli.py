from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from stringart.cli import app
from stringart.generator.export import load_sequence_file

SMALL_CFG = """\
num_pins: 48
max_lines: 80
min_distance: 6
resolution: 64
recent_pins_window: 3
"""


@pytest.fixture
def image(tmp_path: Path) -> Path:
    yy, xx = np.mgrid[0:80, 0:100]
    gray = (255 * np.clip(np.hypot(xx - 50, yy - 40) / 50, 0, 1)).astype(np.uint8)
    p = tmp_path / "face.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(p)
    return p


@pytest.fixture
def cfg_file(tmp_path: Path) -> Path:
    p = tmp_path / "small.yaml"
    p.write_text(SMALL_CFG, encoding="utf-8")
    return p


def _run(*args: str):
    return CliRunner().invoke(app, ["generate", *args])


def test_generate_end_to_end(image: Path, cfg_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    r = _run(str(image), "-c", str(cfg_file), "-o", str(out), "--quiet")
    assert r.exit_code == 0, r.output
    for suffix in (".stringart.json", ".sequence.txt", ".preview.png", ".compare.png", ".target.png"):
        assert (out / f"face{suffix}").is_file()
    doc = load_sequence_file(out / "face.stringart.json")
    assert doc.board.num_pins == 48 and doc.stats.num_lines > 0
    assert "lines in" in r.output and "SSIM" in r.output


def test_overrides_crop_and_name(image: Path, cfg_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "o2"
    r = _run(
        str(image), "-c", str(cfg_file), "-o", str(out), "-q",
        "--pins", "60", "--max-lines", "30", "--line-weight", "80", "--seed", "3",
        "--crop", "10,5,70", "--name", "custom",
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    doc = load_sequence_file(out / "custom.stringart.json")
    assert doc.board.num_pins == 60
    assert doc.stats.num_lines <= 30
    assert doc.algorithm.params["line_weight"] == 80 and doc.algorithm.params["seed"] == 3
    assert doc.source_image is not None and doc.source_image.crop == (10, 5, 70)


def test_progress_bar_runs(image: Path, cfg_file: Path, tmp_path: Path) -> None:
    r = _run(str(image), "-c", str(cfg_file), "-o", str(tmp_path / "o3"))
    assert r.exit_code == 0, r.output


def test_bad_config_exits_2_with_message(image: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("num_pins: many\n", encoding="utf-8")
    r = _run(str(image), "-c", str(bad), "-o", str(tmp_path / "x"))
    assert r.exit_code == 2
    assert "num_pins" in r.output and "Traceback" not in r.output


def test_invalid_override_and_crop(image: Path, cfg_file: Path, tmp_path: Path) -> None:
    r = _run(str(image), "-c", str(cfg_file), "-o", str(tmp_path / "x"), "--line-weight", "999")
    assert r.exit_code == 2 and "line_weight" in r.output
    r = _run(str(image), "-c", str(cfg_file), "-o", str(tmp_path / "x"), "--crop", "50,50,500", "-q")
    assert r.exit_code == 2 and "outside" in r.output
    r = _run(str(image), "-c", str(cfg_file), "-o", str(tmp_path / "x"), "--crop", "a,b")
    assert r.exit_code == 2


def test_missing_image(tmp_path: Path) -> None:
    r = _run(str(tmp_path / "nope.jpg"))
    assert r.exit_code == 2


def test_cutout_bg_option(cfg_file: Path, tmp_path: Path) -> None:
    rgba = np.zeros((80, 80, 4), dtype=np.uint8)
    rgba[20:60, 20:60] = (90, 90, 90, 255)  # opaque subject, transparent background
    img = tmp_path / "cut.png"
    Image.fromarray(rgba, mode="RGBA").save(img)
    for mode, weight in (("dark", 0.3), ("light", 0.0)):
        out = tmp_path / mode
        r = _run(str(img), "-c", str(cfg_file), "-o", str(out), "-q", "--cutout-bg", mode)
        assert r.exit_code == 0, r.output
        params = load_sequence_file(out / "cut.stringart.json").algorithm.params
        assert params["alpha_background"] == mode and params["alpha_background_weight"] == weight
    r = _run(str(img), "-c", str(cfg_file), "-o", str(tmp_path / "bad"), "-q", "--cutout-bg", "grey")
    assert r.exit_code == 2
