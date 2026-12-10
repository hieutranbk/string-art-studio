import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig, load_scene_config
from stringart.render.camera import CameraRig, View
from stringart.render.hand import HandRig, ShadowSpec, apply_affine, load_hand_set
from stringart.render.scene import scene_geometry

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"
W, H = 1080, 1920


@pytest.fixture(scope="module")
def scene() -> SceneConfig:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    return cfg.model_copy(
        update={"hands": cfg.hands.model_copy(update={"sprites_dir": ROOT / "assets/hands"})}
    )


def _rig(scene: SceneConfig, detail: float = 1.0) -> HandRig:
    geo = scene_geometry(scene, 200, PinNumbering())
    return HandRig(scene.hands, geo, (W, H), sprites=load_hand_set(SET_DIR), detail=detail)


def _gray() -> np.ndarray:
    f = np.full((H, W, 4), 200, np.uint8)
    f[..., 3] = 255
    return f


def test_shadow_falls_in_the_light_direction_and_is_soft(scene: SceneConfig) -> None:
    rig = _rig(scene)
    xy = tuple(rig.geometry.pins_xy[60])
    pl = rig.place(xy, 0.0)
    plain, shaded = _gray(), _gray()
    rig.draw(plain, [(pl, 1.0)])
    spec = ShadowSpec((16.0, 24.0), 8.0, 0.4)
    rig.draw(shaded, [(pl, 1.0)], shadow=spec)
    dark = plain[..., 0].astype(int) - shaded[..., 0].astype(int)
    hand = plain[..., 0] != 200  # pixels covered by the hand
    shadow_only = (dark > 0) & ~hand
    assert shadow_only.sum() > 1000
    # soft: many grey levels, no hard step, at most opacity x 200 darker
    assert len(np.unique(dark[shadow_only])) > 15
    assert dark.max() <= round(0.4 * 200) + 1


def test_shadow_mask_is_shifted_and_blurred() -> None:
    alpha = np.zeros((200, 200), np.uint8)
    cv2.circle(alpha, (80, 80), 30, 255, -1)
    out = HandRig._shadow_mask(alpha, ShadowSpec((16.0, 24.0), 6.0, 0.4))
    ys, xs = np.mgrid[0:200, 0:200]
    w0, w1 = alpha.astype(float), out.astype(float)
    c0 = np.array([(xs * w0).sum(), (ys * w0).sum()]) / w0.sum()
    c1 = np.array([(xs * w1).sum(), (ys * w1).sum()]) / w1.sum()
    assert c1 - c0 == pytest.approx((16, 24), abs=1.0)  # shifted in the light direction
    assert w1.sum() == pytest.approx(w0.sum(), rel=0.03)  # blur keeps the mass
    edge = out[110, 60:140].astype(int)  # across the shadow edge: gradual ramp
    assert len(np.unique(edge)) > 10 and np.abs(np.diff(edge)).max() < 40


def test_shadow_grows_with_height_and_follows_the_camera(scene: SceneConfig) -> None:
    from stringart.render.hand import HandAnimator

    geo = scene_geometry(scene, 200, PinNumbering())
    seq = np.array([0, 100, 20, 120])
    start = np.arange(3) * 1.0
    anim = HandAnimator(scene.hands, geo, (W, H), seq, start, start + 1.0, sprites=load_hand_set(SET_DIR))
    low, high = anim.shadow_spec(0.0), anim.shadow_spec(1.0)
    assert math.hypot(*high.offset) == pytest.approx(3 * math.hypot(*low.offset))  # (0.5 + h)
    assert high.sigma == pytest.approx(1.5 * low.sigma)
    cam = np.array([[2.0, 0.0, -500.0], [0.0, 2.0, -900.0]])
    zoomed = anim.shadow_spec(0.0, cam, zoom=2.0)
    assert zoomed.offset == pytest.approx((2 * low.offset[0], 2 * low.offset[1]))
    assert zoomed.sigma == pytest.approx(2 * low.sigma)


def test_presets_light_hand_and_board_from_the_same_side(scene: SceneConfig) -> None:
    for name in ("topdown_wood_vertical", "topdown_wood_landscape", "horizontal_wood"):
        cfg = load_scene_config(ROOT / "configs" / "scene" / f"{name}.yaml")
        a = math.atan2(cfg.hands.shadow.offset[1], cfg.hands.shadow.offset[0])
        b = math.atan2(cfg.board.shadow_offset_px[1], cfg.board.shadow_offset_px[0])
        assert abs(math.degrees(a - b)) < 10, name


def test_drawing_through_the_camera_keeps_the_fingertip(scene: SceneConfig) -> None:
    rig = _rig(scene, detail=2.5)
    xy = tuple(rig.geometry.pins_xy[150])
    pl = rig.place(xy, 0.0)
    cam_rig = CameraRig(scene, rig.geometry, 2.0, 10.0, 12.0)
    view = View(xy[0] + 30, xy[1] - 20, 2.5, 0.3)
    cam = CameraRig.matrix(view, cam_rig.frame_center)
    expect = apply_affine(cam, xy)
    for level in (0, 1):
        m, spr = rig._level_matrix(pl, level, cam)
        assert apply_affine(m, spr.fingertip) == pytest.approx(expect, abs=0.6)


def test_high_detail_sprites_are_sharper_when_zoomed(scene: SceneConfig) -> None:
    def lap_var(rig: HandRig) -> float:
        xy = tuple(rig.geometry.pins_xy[150])
        pl = rig.place(xy, 0.0)
        cam = CameraRig.matrix(View(xy[0], xy[1] + 60, 2.5, 0.0), ((W - 1) / 2, (H - 1) / 2))
        f = _gray()
        rig.draw(f, [(pl, 1.0)], camera=cam, zoom=2.5)
        g = cv2.cvtColor(f[..., :3], cv2.COLOR_RGB2GRAY)
        box = g[H // 2 - 400 : H // 2 + 200, W // 2 - 400 : W // 2 + 400]
        return float(cv2.Laplacian(box, cv2.CV_64F).var())

    assert lap_var(_rig(scene, detail=2.5)) > 1.3 * lap_var(_rig(scene, detail=1.0))


@pytest.mark.slow
def test_cli_render_with_hands_and_intro_zoom(tmp_path: Path) -> None:
    import yaml
    from PIL import Image
    from test_hand_thread import _scene
    from typer.testing import CliRunner

    from stringart.cli import app
    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image

    data = _scene().model_dump(mode="json")
    data["camera"] = {"intro_zoom": 2.5, "intro_pan": True, "handheld_noise_px": 2.0, "outro_push_in": 1.05}
    data["timing"].update({"intro_s": 1.0, "outro_s": 2.5, "target_duration_s": 6})
    scene = tmp_path / "scene.yaml"
    scene.write_text(yaml.safe_dump(data), encoding="utf-8")
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=40, recent_pins_window=3,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    seq_file = generate_from_image(img, cfg, tmp_path).paths.json
    out = tmp_path / "clip.mp4"
    r = CliRunner().invoke(app, ["render", str(seq_file), "-s", str(scene), "-o", str(out), "-q"])
    assert r.exit_code == 0, r.output
    assert out.stat().st_size > 1000
