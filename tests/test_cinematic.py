"""Cinematic hand mode (task 5.11): track export, Blender frame loading and compositing (no Blender)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from stringart.config import SceneConfig, load_scene_config
from stringart.render import preview_scene
from stringart.render.cinematic import (
    FRAMES_FILE,
    SPRITE_PX_PER_UNIT,
    CinematicError,
    CinematicFrames,
    draw_image,
    export_track,
    pack_nails,
)
from stringart.render.hand import ShadowSpec

PRESET = Path("configs/scene/topdown_wood_landscape.yaml")


@pytest.fixture(scope="module")
def seq_file(tmp_path_factory) -> Path:
    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image

    d = tmp_path_factory.mktemp("cine")
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = d / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=12, recent_pins_window=3,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    return generate_from_image(img, cfg, d).paths.json


def _scene(**timing) -> SceneConfig:
    cfg = load_scene_config(PRESET)
    data = cfg.model_dump(mode="json")
    data["background"]["file"] = None
    data["timing"].update({"intro_s": 1.0, "outro_s": 1.0, "target_duration_s": 5, **timing})
    return preview_scene(SceneConfig.model_validate(data))


def test_export_track_covers_the_intro(seq_file: Path, tmp_path: Path) -> None:
    scene = _scene()
    path = export_track(seq_file, scene, tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    fps = scene.output.fps
    assert doc["sprite_px_per_unit"] == SPRITE_PX_PER_UNIT
    assert (doc["width"], doc["height"], doc["fps"]) == (scene.output.width, scene.output.height, fps)
    assert [f["frame"] for f in doc["frames"]] == list(range(int(np.ceil(1.0 * fps - 1e-9))))
    zooms = [f["zoom"] for f in doc["frames"]]
    assert zooms[0] > 2.0 and zooms[-1] < zooms[0]  # the intro close-up zooms out
    for f in doc["frames"]:
        assert f["px_per_unit"] > 0 and f["reach_px"] > 0
        assert len(f["view_rel"]) == 4
        assert np.linalg.norm(f["light"]) == pytest.approx(1.0, abs=1e-5)
        assert f["light"][2] > 0  # the light comes from above
    # replaying the animation is deterministic
    again = json.loads(export_track(seq_file, scene, tmp_path / "b").read_text(encoding="utf-8"))
    assert again == doc


def test_export_track_range_and_errors(seq_file: Path, tmp_path: Path) -> None:
    scene = _scene()
    doc = json.loads(export_track(seq_file, scene, tmp_path, 0.5, 1.5).read_text(encoding="utf-8"))
    ts = [f["t"] for f in doc["frames"]]
    assert min(ts) >= 0.5 and max(ts) < 1.5
    with pytest.raises(CinematicError, match="empty time range"):
        export_track(seq_file, scene, tmp_path, 1.0, 1.0)
    tilted = scene.model_copy(update={"view": scene.view.model_copy(update={"tilt_deg": 35.0})})
    with pytest.raises(CinematicError, match="top-down"):
        export_track(seq_file, tilted, tmp_path)


def test_pack_nails_layout() -> None:
    nails = np.zeros((2, 3, 4), np.uint8)
    nails[0, 0] = (200, 200, 200, 255)
    nails[0, 1] = (100, 100, 100, 128)
    tip = np.zeros((2, 3, 4), np.uint8)
    tip[0, 0] = (255, 255, 0, 255)  # tip mask 1, finger id 5 (linear 1.0)
    tip[0, 1] = (0, 124, 0, 255)  # sRGB 124 ~ linear 0.2 -> finger 1
    out = pack_nails(nails, tip)
    assert tuple(out[0, 0]) == (200, 255, 255, 255)
    assert tuple(out[0, 1]) == (100, 0, 51, 128)
    assert not out[1].any() and not out[0, 2].any()  # no coverage: all zero


def _fake_frames(d: Path, scene: SceneConfig, frames: dict[int, dict], mirror: bool = False) -> None:
    """track.json + frames.json + a solid 40x20 'hand' per rendered frame (no Blender)."""
    st = scene.hands.style
    track = {
        "version": 1,
        "sprite_px_per_unit": SPRITE_PX_PER_UNIT,
        "width": scene.output.width,
        "height": scene.output.height,
        "fps": scene.output.fps,
        "style": {"bracelet": st.bracelet, "ring": st.ring},
        "frames": [{"frame": f, "tip": [300.0, 200.0], "mirror": mirror} for f in frames],
    }
    (d / "track.json").write_text(json.dumps(track), encoding="utf-8")
    (d / FRAMES_FILE).write_text(
        json.dumps({"frames": {str(k): v for k, v in frames.items()}}), encoding="utf-8"
    )
    for f, v in frames.items():
        if v.get("empty"):
            continue
        img = np.zeros((20, 40, 4), np.uint8)
        img[:, :] = (200, 150, 120, 255)
        img[:, :10, 3] = 0  # transparent left quarter
        Image.fromarray(img).save(d / f"f{f:05d}.beauty.png")
        Image.fromarray(np.zeros((20, 40, 4), np.uint8)).save(d / f"f{f:05d}.nails.png")
        Image.fromarray(np.zeros((20, 40, 4), np.uint8)).save(d / f"f{f:05d}.nailtip.png")


def test_frames_placement_and_mirror(tmp_path: Path) -> None:
    scene = _scene()
    frames = {3: {"pinch": [30.0, 10.0], "zoom": 2.0, "size": [40, 20]}, 4: {"empty": True}}
    _fake_frames(tmp_path, scene, frames)
    cf = CinematicFrames.load(tmp_path, scene)
    assert cf.image(0) is None  # not covered: sprites
    assert cf.image(4) == (None, None)  # covered, out of view
    img, m = cf.image(3)
    assert img.shape == (20, 40, 4)
    assert img[5, 20, 3] == 255 and img[5, 2, 3] == 0
    assert img[5, 20, 0] == 200  # opaque: premultiplied = straight
    np.testing.assert_allclose(m @ [30.0, 10.0, 1.0], [300.0, 200.0])  # pinch -> fingertip
    np.testing.assert_allclose(m[:, :2], np.eye(2) * 0.5)  # zoom 2: two render px per layout px
    _fake_frames(tmp_path, scene, frames, mirror=True)
    img_m, m_m = CinematicFrames.load(tmp_path, scene).image(3)
    np.testing.assert_array_equal(img_m, img[:, ::-1])
    np.testing.assert_allclose(m_m @ [39 - 30.0, 10.0, 1.0], [300.0, 200.0])


def test_frames_must_match_the_scene(tmp_path: Path) -> None:
    scene = _scene()
    _fake_frames(tmp_path, scene, {0: {"empty": True}})
    other = scene.model_copy(update={"output": scene.output.model_copy(update={"fps": 30.0})})
    with pytest.raises(CinematicError, match="fps"):
        CinematicFrames.load(tmp_path, other)
    style = scene.hands.style.model_copy(update={"bracelet": "gold_bangle"})
    hands = scene.hands.model_copy(update={"style": style})
    with pytest.raises(CinematicError, match="accessories"):
        CinematicFrames.load(tmp_path, scene.model_copy(update={"hands": hands}))
    with pytest.raises(CinematicError, match="not found"):
        CinematicFrames.load(tmp_path / "missing", scene)


def test_draw_image_with_shadow() -> None:
    frame = np.full((100, 100, 4), 200, np.uint8)
    img = np.zeros((10, 10, 4), np.uint8)
    img[...] = (50, 50, 50, 255)
    m = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 20.0]])
    draw_image(frame, img, m, 1.0, ShadowSpec((15.0, 0.0), 0.5, 0.5))
    assert tuple(frame[25, 25, :3]) == (50, 50, 50)  # the image
    assert frame[25, 40, 0] < 150  # its shadow, shifted right
    assert frame[60, 60, 0] == 200  # untouched
    before = frame.copy()
    draw_image(frame, img, np.array([[1.0, 0.0, 500.0], [0.0, 1.0, 500.0]]))  # off frame: no-op
    np.testing.assert_array_equal(frame, before)


def test_render_image_hides_the_main_hand(seq_file: Path) -> None:
    from stringart.render import build_render

    scene = _scene()
    rs = build_render(seq_file, scene)
    st, _ = rs.hands.samples(0.5, 1.0 / scene.output.fps)[-1]
    frame = np.full((scene.output.height, scene.output.width, 4), 90, np.uint8)
    rs.hands.render_image(frame, st, None, None)
    assert (frame == 90).all()


@pytest.mark.slow
def test_render_video_with_hand_frames(seq_file: Path, tmp_path: Path) -> None:
    """End to end with fake Blender frames on the first frames of the intro."""
    from stringart.render import render_video

    scene = _scene()
    frames = {f: {"pinch": [30.0, 10.0], "zoom": 1.0, "size": [40, 20]} for f in range(3)}
    _fake_frames(tmp_path, scene, frames)
    res = render_video(seq_file, scene, tmp_path / "cine.mp4", hand_frames=tmp_path)
    assert res.video.is_file() and res.video.stat().st_size > 0


def test_cli_cinematic_track(seq_file: Path, tmp_path: Path) -> None:
    import yaml
    from typer.testing import CliRunner

    from stringart.cli import app

    data = load_scene_config(PRESET).model_dump(mode="json")
    data["background"]["file"] = None
    data["timing"].update({"intro_s": 0.5, "outro_s": 1.0, "target_duration_s": 4})
    scene = tmp_path / "scene.yaml"
    scene.write_text(yaml.safe_dump(data), encoding="utf-8")
    out = tmp_path / "track"
    r = CliRunner().invoke(
        app, ["cinematic-track", str(seq_file), "-s", str(scene), "-o", str(out), "--preview"]
    )
    assert r.exit_code == 0, r.output
    assert "hand frames" in r.output
    assert len(json.loads((out / "track.json").read_text(encoding="utf-8"))["frames"]) == 8  # 0.5 s @ 15 fps
    r = CliRunner().invoke(app, ["render", str(seq_file), "-s", str(scene), "--hand-frames", str(out), "-q"])
    assert r.exit_code == 2 and "frames.json" in r.output  # Blender has not run
