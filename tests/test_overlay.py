from pathlib import Path

import numpy as np
import pytest

from stringart.config import OverlayConfig, SceneConfig, load_scene_config
from stringart.render import scale_scene, unsupported_features
from stringart.render.compositor import Overlay, format_counter, text_sprite

ROOT = Path(__file__).resolve().parents[1]
W, H = 540, 960
LABELS = np.array([1, 87, 143, 20, 150, 60])  # 5 lines


def _frame() -> np.ndarray:
    f = np.full((H, W, 4), 120, np.uint8)
    f[..., 3] = 255
    return f


def _changed(cfg: OverlayConfig, t: float = 1.0, committed: int = 2) -> np.ndarray:
    a = _frame()
    Overlay(cfg, W, H, LABELS).apply(a, t, committed)
    return np.abs(a.astype(int) - _frame().astype(int)).max(axis=2) > 0


def test_counter_text() -> None:
    fmt = OverlayConfig().counter_format
    assert format_counter(fmt, 1234, 4000, 87, 143) == "Bước 1.234 / 4.000 · Đinh 87 → 143"
    assert format_counter("{step}/{total}", 1234567, 2000000, 1, 2, sep=",") == "1,234,567/2,000,000"
    ov = Overlay(OverlayConfig(counter=True), W, H, LABELS)
    assert ov.counter_text(0) == "Bước 0 / 5 · Đinh 1 → 87"  # the line being strung
    assert ov.counter_text(2) == "Bước 2 / 5 · Đinh 143 → 20"
    assert ov.counter_text(5) == "Bước 5 / 5 · Đinh 150 → 60"  # done: last line
    with pytest.raises(ValueError, match="counter_format"):
        OverlayConfig(counter_format="{steps}")


def test_everything_off_leaves_the_frame_untouched() -> None:
    ov = Overlay(OverlayConfig(), W, H, LABELS)
    assert not ov.enabled
    assert not _changed(OverlayConfig()).any()


def test_each_element_draws_only_in_its_place() -> None:
    m = 40
    c = _changed(OverlayConfig(counter=True))
    ys, xs = np.nonzero(c)
    assert c.any() and ys.min() >= m and xs.min() >= m and ys.max() < H / 3 and xs.max() < W  # top left
    c = _changed(OverlayConfig(counter=True, counter_position="bottom_right"))
    ys, xs = np.nonzero(c)
    assert ys.min() > H / 2 and xs.max() <= W - m
    c = _changed(OverlayConfig(watermark="@studio"))
    ys, xs = np.nonzero(c)
    assert ys.min() > H * 0.8 and xs.min() > W / 2  # bottom right corner
    c = _changed(OverlayConfig(progress_bar=True, bar_height_px=6))
    ys, _ = np.nonzero(c)
    assert ys.min() == H - 6 and ys.max() == H - 1


def test_progress_bar_length_follows_the_progress() -> None:
    cfg = OverlayConfig(progress_bar=True, bar_color="#ff0000", backdrop_opacity=0.0, bar_opacity=1.0)
    for committed, frac in ((0, 0.0), (2, 0.4), (5, 1.0)):
        f = _frame()
        Overlay(cfg, W, H, LABELS).apply(f, 1.0, committed)
        row = f[H - 1, :, 0].astype(int)
        filled = int((row == 255).sum())
        assert abs(filled - frac * W) <= 1, committed
        assert (f[: H - 6, :, :3] == 120).all()  # nothing above the bar


def test_title_fades_in_and_out() -> None:
    cfg = OverlayConfig(title="Nikola Tesla", title_s=3.0)

    def ink(t: float) -> int:
        f = _frame()
        Overlay(cfg, W, H, LABELS).apply(f, t, 0)
        return int(np.abs(f[..., :3].astype(int) - 120).sum())

    assert ink(0.0) == 0
    assert 0 < ink(0.2) < ink(1.5)
    assert ink(1.5) > ink(2.8) > 0
    assert ink(3.2) == 0
    ys, _ = np.nonzero(_changed(cfg, t=1.5))
    assert ys.max() < H / 4  # near the top


def test_custom_colours_and_text_sprite() -> None:
    spr = text_sprite("Bước", 40, "#ff0000", None, 600)
    a = spr[..., 3] > 250
    assert a.any() and (spr[a][:, 0] > 240).all() and (spr[a][:, 1] < 10).all()  # opaque red ink
    assert spr.flags.writeable is False
    with_bg = text_sprite("Bước", 40, "#ffffff", None, 600, "#000000", 0.5)
    assert with_bg.shape[1] > spr.shape[1] and with_bg[with_bg.shape[0] // 2, 3, 3] > 0  # backdrop


def test_preview_scales_overlay_sizes() -> None:
    cfg = SceneConfig.model_validate({"overlay": {"counter": True, "counter_size_px": 34, "margin_px": 40}})
    half = scale_scene(cfg, 0.5)
    assert half.overlay.counter_size_px == 17 and half.overlay.margin_px == 20
    assert half.overlay.bar_height_px == cfg.overlay.bar_height_px / 2


def test_overlay_no_longer_listed_as_unsupported() -> None:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    on = cfg.model_copy(update={"overlay": OverlayConfig(counter=True, progress_bar=True, title="x")})
    assert unsupported_features(on) == []


@pytest.mark.slow
def test_cli_render_with_overlay(tmp_path: Path) -> None:
    import yaml
    from PIL import Image
    from typer.testing import CliRunner

    from stringart.cli import app
    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image

    data = {
        "output": {"width": 320, "height": 240, "fps": 20},
        "background": {"type": "solid", "color": "#e0dcd4"},
        "board": {"diameter_px": 200, "center": [160, 120], "rim_width_px": 12},
        "pins": {"radius_px": 1.6, "inset_px": 4, "labels_every": 0},
        "overlay": {"counter": True, "progress_bar": True, "title": "Test", "watermark": "@me",
                    "counter_size_px": 12, "title_size_px": 20, "watermark_size_px": 10, "margin_px": 8},
        "timing": {"intro_s": 0.5, "outro_s": 0.5, "target_duration_s": 3, "speed_profile": "constant"},
    }  # fmt: skip
    scene = tmp_path / "scene.yaml"
    scene.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=60, recent_pins_window=3,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    seq_file = generate_from_image(img, cfg, tmp_path).paths.json
    out = tmp_path / "clip.mp4"
    r = CliRunner().invoke(app, ["render", str(seq_file), "-s", str(scene), "-o", str(out)])
    assert r.exit_code == 0, r.output
    assert "overlay" not in r.output.replace(str(tmp_path), "")
    thumb = np.asarray(Image.open(out.with_name("clip.thumb.png")))
    assert thumb[-1, :, 0].mean() > 200  # full progress bar (white) on the last frame
