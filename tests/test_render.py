import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from stringart.cli import _default_video_path, _resolve_scene, app
from stringart.config import GeneratorConfig, PinNumbering, SceneConfig, load_scene_config
from stringart.generator import generate_from_image
from stringart.render import preview_scene, scale_scene, unsupported_features
from stringart.render.canvas import ThreadCanvas
from stringart.render.encoder import find_ffmpeg
from stringart.render.scene import render_static_layers

ROOT = Path(__file__).resolve().parents[1]

SMALL_SCENE = """\
output: { width: 320, height: 240, fps: 20, crf: 20 }
background: { type: solid, color: "#e0dcd4" }
board: { diameter_px: 220, center: [160, 120], rim_width_px: 12, face_noise: 0.0 }
pins: { radius_px: 1.6, inset_px: 4, labels_every: 0 }
timing: { intro_s: 0.5, outro_s: 0.5, target_duration_s: 3, speed_profile: ramp,
          ramp: { slow_lines: 3, slow_seconds_per_line: 0.2, accel_portion: 0.2, end_slow_lines: 2 } }
"""


@pytest.fixture(scope="module")
def sequence_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("seq")
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=120, recent_pins_window=3,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    return generate_from_image(img, cfg, tmp).paths.json


@pytest.fixture
def scene_file(tmp_path: Path) -> Path:
    p = tmp_path / "small.yaml"
    p.write_text(SMALL_SCENE, encoding="utf-8")
    return p


def _run(*args: str):
    return CliRunner().invoke(app, ["render", *args])


# ---------------------------------------------------------------- fast


def test_resolve_scene_and_default_path(tmp_path: Path) -> None:
    assert _resolve_scene(None, "minimal_bg").name == "minimal_bg.yaml"
    assert _resolve_scene(None, None).name == "minimal_bg.yaml"
    assert _resolve_scene(Path("configs/scene/horizontal_wood.yaml"), None).is_file()
    with pytest.raises(Exception, match="not found"):
        _resolve_scene(None, "no_such_preset")
    with pytest.raises(Exception, match="either"):
        _resolve_scene(Path("a.yaml"), "minimal_bg")
    assert _default_video_path(tmp_path / "p.stringart.json", False) == tmp_path / "p.mp4"
    assert _default_video_path(tmp_path / "p.stringart.json", True) == tmp_path / "p.preview.mp4"


def test_preview_scene_halves_everything() -> None:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    pv = preview_scene(cfg)
    assert (pv.output.width, pv.output.height, pv.output.fps) == (540, 960, 15)
    assert pv.board.diameter_px == cfg.board.diameter_px / 2
    assert pv.board.center == (cfg.board.center[0] / 2, cfg.board.center[1] / 2)
    assert pv.pins.radius_px == cfg.pins.radius_px / 2 and pv.pins.label_size_px == cfg.pins.label_size_px / 2
    odd = scale_scene(SceneConfig.model_validate({"output": {"width": 1080, "height": 1920}}), 0.37)
    assert odd.output.width % 2 == 0 and odd.output.height % 2 == 0


def test_unsupported_features_listed() -> None:
    notes = unsupported_features(load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml"))
    assert not any("hands" in n or "sheet" in n for n in notes)  # hands rendered since task 3.4
    assert not any("camera" in n or "post" in n for n in notes)  # rendered since task 2.7
    assert unsupported_features(SceneConfig()) == []


def test_cli_argument_errors(sequence_file: Path, scene_file: Path, tmp_path: Path) -> None:
    r = _run(str(sequence_file), "-s", str(scene_file), "--duration", "5", "--lines-per-second", "10")
    assert r.exit_code == 2 and "either" in r.output
    r = _run(str(sequence_file), "--preset", "nope")
    assert r.exit_code == 2 and "not found" in r.output
    bad = tmp_path / "bad.yaml"
    bad.write_text("board: { diameter: 3 }\n", encoding="utf-8")
    r = _run(str(sequence_file), "-s", str(bad))
    assert r.exit_code == 2 and "unknown key" in r.output and "Traceback" not in r.output
    r = _run(str(sequence_file), "-s", str(scene_file), "--duration", "0.5")
    assert r.exit_code == 2 and "no time to draw" in r.output


def test_active_line_grows_along_the_chord() -> None:
    cfg = SceneConfig.model_validate(
        {
            "output": {"width": 200, "height": 200},
            "board": {"diameter_px": 180, "center": [100, 100], "rim_width_px": 10, "face_noise": 0},
            "pins": {"labels_every": 0, "radius_px": 1.5},
        }  # fmt: skip
    )
    layers = render_static_layers(cfg, 40, PinNumbering(), 64)
    cv = ThreadCanvas(layers, [0, 20, 5], 40, PinNumbering(), 0.3, 64, "#000000")
    base = cv.compose(progress=0.0)
    half = cv.compose(progress=0.5)
    end = cv.active_end(0.5)
    start = cv.pins_local[0] + [cv.x0, cv.y0]
    target = cv.pins_local[20] + [cv.x0, cv.y0]
    np.testing.assert_allclose(end, (start + target) / 2)
    changed = np.argwhere(np.abs(half.astype(int) - base.astype(int)).sum(axis=2) > 0)
    assert len(changed) > 10
    ys = changed[:, 0]
    assert ys.min() >= min(start[1], end[1]) - 2 and ys.max() <= max(start[1], end[1]) + 2  # only first half
    full = cv.compose(progress=0.999)
    cv.commit_to(1)
    committed = cv.compose(progress=0.0)
    assert np.abs(full.astype(int) - committed.astype(int)).max() <= 40  # pulled line ~ committed line
    cv.commit_to(2)
    assert cv.active_end(0.5) is None  # nothing left to pull


# ---------------------------------------------------------------- slow (ffmpeg)


def _probe_frames(path: Path, w: int, h: int) -> np.ndarray:
    vf = "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int"
    raw = subprocess.run(
        [
            find_ffmpeg(),
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


@pytest.mark.slow
def test_cli_render_end_to_end(sequence_file: Path, scene_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "v" / "clip.mp4"
    r = _run(str(sequence_file), "-s", str(scene_file), "-o", str(out), "--duration", "3", "-q")
    assert r.exit_code == 0, r.output
    assert "60 frames 320x240 @ 20 fps = 3.00s" in r.output
    frames = _probe_frames(out, 320, 240)
    assert len(frames) == 60  # exactly 3 s at 20 fps
    thumb = np.asarray(Image.open(out.with_name("clip.thumb.png")))
    assert np.abs(frames[-1].astype(int) - thumb.astype(int)).mean() < 2
    markers = json.loads(out.with_name("clip.markers.json").read_text(encoding="utf-8"))
    assert markers["n_frames"] == 60 and markers["duration_s"] == 3.0
    # drawing phase: the image changes on every frame (slow lines are pulled progressively)
    f0, f1 = int(round(markers["intro_end_s"] * 20)), int(markers["draw_end_s"] * 20)
    diffs = np.abs(np.diff(frames[f0 : f1 + 1].astype(int), axis=0)).max(axis=(1, 2, 3))
    assert (diffs > 3).all()


@pytest.mark.slow
def test_cli_render_preview_and_lines_per_second(sequence_file: Path, scene_file: Path) -> None:
    r = _run(str(sequence_file), "-s", str(scene_file), "--preview", "--lines-per-second", "60", "-q")
    assert r.exit_code == 0, r.output
    out = sequence_file.with_name(sequence_file.name.replace(".stringart.json", ".preview.mp4"))
    frames = _probe_frames(out, 160, 120)
    assert "160x120 @ 15 fps" in r.output and len(frames) >= 15
