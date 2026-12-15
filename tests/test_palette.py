"""Task 5.13: thread palettes (manual + automatic by histogram and dithering error)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stringart.config import GeneratorConfig
from stringart.generator.darkness import hex_to_linear_rgb
from stringart.generator.palette import (
    THREAD_COLORS,
    auto_palette,
    candidate_votes,
    dither_error,
    dither_fs,
    dither_preview,
    manual_palette,
    swatches,
)
from stringart.generator.preprocess import preprocess

WHITE = "#ffffff"


def _rgb(name: str) -> tuple[int, int, int]:
    c = THREAD_COLORS[name]
    return tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))


def _three_colour_cutout(path: Path, size: int = 240) -> None:
    """Black / red / blue stripes inside a disc subject, transparent green background."""
    yy, xx = np.mgrid[:size, :size]
    subject = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (0.42 * size) ** 2
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = _rgb("green")  # removed background: its colour must not reach the palette
    band = (xx * 3) // size
    for k, name in enumerate(("black", "red", "blue")):
        rgba[subject & (band == k), :3] = _rgb(name)
    rgba[..., 3] = np.where(subject, 255, 0)
    Image.fromarray(rgba, mode="RGBA").save(path)


def _cfg(**pre: object) -> GeneratorConfig:
    base: dict[str, object] = {"auto_crop": "center", "face_importance": False, "clahe": False}
    base.update(pre)
    return GeneratorConfig(resolution=120, thread={"background": WHITE}, preprocess=base)


@pytest.fixture(scope="module")
def cutout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("palette") / "three.png"
    _three_colour_cutout(path)
    return path


def test_auto_palette_recovers_three_colours(cutout: Path) -> None:
    t = preprocess(cutout, _cfg(), with_color=True)
    pal = auto_palette(t, WHITE, k=3)
    assert set(pal.names) == {"black", "red", "blue"}
    assert pal.names[0] == "black" and "green" not in pal.names
    assert pal.error is not None and pal.error < 5.0
    pal4 = auto_palette(t, WHITE, k=4)
    assert {"black", "red", "blue"} <= set(pal4.names) and "green" not in pal4.names


def test_auto_palette_ignores_the_removed_background_even_when_dark(cutout: Path) -> None:
    t = preprocess(cutout, _cfg(alpha_background="dark"), with_color=True)
    pal = auto_palette(t, WHITE, k=3)
    assert set(pal.names) == {"black", "red", "blue"}


def test_preprocess_with_color_flag(cutout: Path) -> None:
    assert preprocess(cutout, _cfg()).color is None
    assert preprocess(cutout, _cfg(), with_color=True).color is not None
    with pytest.raises(ValueError, match="1.."):
        auto_palette(preprocess(cutout, _cfg(), with_color=True), WHITE, k=0)


def test_manual_palette() -> None:
    pal = manual_palette(["Black", "dark-red", "#1F4FBF", "#123456"])
    assert pal.names == ("black", "dark_red", "blue", "#123456")
    assert pal.colors == ("#000000", "#7a1020", "#1f4fbf", "#123456")
    assert len(pal) == 4
    with pytest.raises(ValueError, match="unknown thread colour"):
        manual_palette(["mauve"])
    with pytest.raises(ValueError, match="twice"):
        manual_palette(["black", "#000000"])
    with pytest.raises(ValueError, match="at least one"):
        manual_palette([])
    assert "white" not in THREAD_COLORS


def test_dither_fs_keeps_mean_and_exact_inks() -> None:
    inks = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    half = np.full((40, 40, 3), 0.5)
    idx = dither_fs(half, inks)
    assert abs(idx.mean() - 0.5) < 0.02
    exact = np.zeros((8, 8, 3))
    assert np.all(dither_fs(exact, inks) == 1)


def test_candidate_votes_pick_the_matching_thread() -> None:
    colors = [THREAD_COLORS[n] for n in ("black", "red", "blue")]
    red = hex_to_linear_rgb(THREAD_COLORS["red"]).astype(np.float64)
    half_red = 1.0 - 0.5 * (1.0 - red)  # half coverage of a red thread
    t = np.stack([np.tile(red, (4, 4, 1)), np.tile(half_red, (4, 4, 1))])
    votes = candidate_votes(t.reshape(8, 4, 3), np.ones((8, 4)), colors)
    assert votes.argmax() == 1 and votes[0] == votes[2] == 0.0


def test_dither_error_prefers_the_right_palette(cutout: Path) -> None:
    from stringart.generator.palette import _working

    t, w = _working(preprocess(cutout, _cfg(), with_color=True), WHITE, 96)
    good = [THREAD_COLORS[n] for n in ("black", "red", "blue")]
    bad = [THREAD_COLORS[n] for n in ("black", "green", "yellow")]
    assert dither_error(t, w, good, WHITE) < dither_error(t, w, bad, WHITE)


def test_dither_preview_and_swatches(cutout: Path) -> None:
    t = preprocess(cutout, _cfg(), with_color=True)
    pal = manual_palette(["black", "red", "blue"])
    img = dither_preview(t, pal, WHITE)
    assert img.shape == (120, 120, 3) and img.dtype == np.uint8
    colours = {tuple(px) for px in img.reshape(-1, 3)}
    assert colours <= {(255, 255, 255), *(_rgb(n) for n in pal.names)}
    assert dither_preview(t, pal, WHITE, size=60).shape == (60, 60, 3)
    strip = swatches(pal, 90)
    assert tuple(strip[0, 0]) == (0, 0, 0) and tuple(strip[0, 89]) == _rgb("blue")


def test_cli_palette(cutout: Path, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from stringart.cli import app

    cfg = tmp_path / "gen.yaml"
    cfg.write_text(
        "resolution: 120\nthread: { background: '#ffffff' }\n"
        "preprocess: { auto_crop: center, face_importance: false, clahe: false }\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(app, ["palette", str(cutout), "-c", str(cfg), "-k", "3", "-o", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "black #000000" in res.output and "red" in res.output and "blue" in res.output
    sheet = Image.open(tmp_path / "three.palette.png")
    assert sheet.size == (240, 120 + 48)
    res = runner.invoke(
        app, ["palette", str(cutout), "-c", str(cfg), "--colors", "black,#c8102e", "-o", str(tmp_path)]
    )
    assert res.exit_code == 0 and "black #000000, red #c8102e" in res.output
    res = runner.invoke(
        app, ["palette", str(cutout), "-c", str(cfg), "--colors", "mauve", "-o", str(tmp_path)]
    )
    assert res.exit_code == 2 and "unknown thread colour" in res.output
    dark = tmp_path / "dark.yaml"
    dark.write_text("thread: { background: '#202020' }\n", encoding="utf-8")
    res = runner.invoke(app, ["palette", str(cutout), "-c", str(dark), "-o", str(tmp_path)])
    assert res.exit_code == 2 and "light board face" in res.output
