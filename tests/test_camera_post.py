import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from stringart.config import PinNumbering, PostConfig, SceneConfig, load_scene_config
from stringart.render import scale_scene
from stringart.render.camera import CameraRig, View, ease_in_out
from stringart.render.compositor import PostFx, vignette_mask
from stringart.render.scene import render_static_layers

ROOT = Path(__file__).resolve().parents[1]


def _scene(**camera: object) -> SceneConfig:
    return SceneConfig.model_validate(
        {
            "output": {"width": 240, "height": 320, "fps": 30},
            "background": {"type": "solid", "color": "#806040"},
            "board": {"diameter_px": 200, "center": [120, 180], "rim_width_px": 14, "face_noise": 0},
            "pins": {"radius_px": 2.0, "inset_px": 5, "labels_every": 5, "label_size_px": 7},
            "camera": camera,
        }
    )


def _rig(cfg: SceneConfig) -> CameraRig:
    layers = render_static_layers(cfg, 60, PinNumbering(), 128)
    return CameraRig(cfg, layers.geometry, intro_s=2.0, draw_end_s=10.0, duration_s=13.0, seed=1)


def _corners_inside(rig: CameraRig, v: View) -> bool:
    """The four output corners map to world points inside the 1x frame (no border revealed)."""
    m = np.vstack([CameraRig.matrix(v, rig.frame_center), [0, 0, 1]])
    inv = np.linalg.inv(m)
    for x, y in [(0, 0), (rig.w - 1, 0), (0, rig.h - 1), (rig.w - 1, rig.h - 1)]:
        wx, wy, _ = inv @ [x, y, 1]
        if not (-0.51 <= wx <= rig.w - 0.49 and -0.51 <= wy <= rig.h - 0.49):
            return False
    return True


def test_ease() -> None:
    xs = np.linspace(0, 1, 101)
    ys = [ease_in_out(x) for x in xs]
    assert ys[0] == 0 and ys[-1] == 1 and ease_in_out(0.5) == pytest.approx(0.5)
    assert all(b >= a for a, b in zip(ys, ys[1:], strict=False))


def test_intro_starts_zoomed_on_the_rim_and_ends_on_the_full_view() -> None:
    rig = _rig(_scene(intro_zoom=2.5, intro_pan=True, intro_focus_deg=300, intro_pan_deg=20))
    v0 = rig.view(0.0)
    assert v0.zoom == pytest.approx(2.5)
    d = math.hypot(v0.cx - rig.board_center[0], v0.cy - rig.board_center[1])
    # the view center sits on the rim (possibly pulled inward by the frame clamp)
    assert d == pytest.approx(rig.rim_radius, rel=0.15)
    assert v0.cy > rig.board_center[1]  # 300 deg: lower half of the rim
    v_hold = rig.view(0.99)  # still zoomed, panned along the rim
    assert v_hold.zoom == pytest.approx(2.5) and (v_hold.cx, v_hold.cy) != (v0.cx, v0.cy)
    v_end = rig.view(2.0)
    assert v_end == View(*rig.frame_center, 1.0, 0.0)
    zooms = [rig.view(t).zoom for t in np.linspace(1.0, 2.0, 30)]
    assert all(b <= a + 1e-12 for a, b in zip(zooms, zooms[1:], strict=False))  # zooming out


def test_outro_push_in_and_handheld() -> None:
    rig = _rig(_scene(outro_push_in=1.06, handheld_noise_px=3, handheld_rot_deg=0.2))
    assert rig.view(10.0).zoom == pytest.approx(rig.overscan)
    assert rig.view(13.0).zoom == pytest.approx(1.06 * rig.overscan)
    zs = [rig.view(t).zoom for t in np.linspace(10, 13, 40)]
    assert all(b >= a - 1e-12 for a, b in zip(zs, zs[1:], strict=False))
    views = [rig.view(t) for t in np.linspace(2.5, 10, 200)]
    offs = np.array([[v.cx - rig.frame_center[0], v.cy - rig.frame_center[1]] for v in views])
    assert np.abs(offs).max() <= 3.0 + 1e-9 and np.abs(offs).max() > 0.5  # moving, within the noise
    assert max(abs(v.rot_deg) for v in views) <= 0.2 + 1e-9
    assert all(_corners_inside(rig, v) for v in views)  # overscan hides the border


def test_no_border_revealed_anywhere() -> None:
    cfg = load_scene_config(ROOT / "configs" / "scene" / "topdown_wood_vertical.yaml")
    layers = render_static_layers(cfg, 200, PinNumbering(), 600)
    rig = CameraRig(cfg, layers.geometry, 2.0, 21.0, 24.0, seed=0)
    for t in np.linspace(0, 24, 241):
        assert _corners_inside(rig, rig.view(float(t))), t


def test_disabled_camera_is_identity() -> None:
    rig = _rig(_scene())
    assert not rig.enabled
    frame = np.random.default_rng(0).integers(0, 255, (320, 240, 4), dtype=np.uint8)
    assert rig.apply(frame, 5.0) is frame


def test_zoom_maps_view_center_to_frame_center() -> None:
    cfg = _scene(intro_zoom=2.0)
    rig = _rig(cfg)
    frame = np.zeros((320, 240, 4), np.uint8)
    v = rig.view(0.0)
    cv2.circle(frame, (int(round(v.cx)), int(round(v.cy))), 2, (255, 255, 255, 255), -1)
    out = rig.apply(frame, 0.0)
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert abs(xs.mean() - rig.frame_center[0]) < 1.5 and abs(ys.mean() - rig.frame_center[1]) < 1.5
    assert len(xs) > 4 * 9  # magnified about 2x in each direction


def test_hires_intro_is_sharper_than_upscaling() -> None:
    cfg = _scene(intro_zoom=2.5)
    layers = render_static_layers(cfg, 60, PinNumbering(), 128)
    rig = CameraRig(cfg, layers.geometry, 2.0, 10.0, 13.0)
    blurry = rig.apply(layers.compose(), 0.0).copy()
    hires = render_static_layers(scale_scene(cfg, 2.5), 60, PinNumbering(), 128).compose()
    rig.set_hires_source(hires, 2.5)
    sharp = rig.apply(layers.compose(), 0.0)

    def sharpness(img: np.ndarray) -> float:
        return float(cv2.Laplacian(cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())

    assert sharpness(sharp) > 1.5 * sharpness(blurry)
    # same framing: images agree once blurred
    b1 = cv2.GaussianBlur(sharp[..., :3].astype(np.float32), (0, 0), 3)
    b2 = cv2.GaussianBlur(blurry[..., :3].astype(np.float32), (0, 0), 3)
    assert np.abs(b1 - b2).mean() < 6


def test_post_effects() -> None:
    gray = np.full((120, 160, 4), 128, np.uint8)
    off = PostFx(PostConfig(), 160, 120)
    assert not off.enabled and np.array_equal(off.apply(gray.copy(), 0), gray)

    vig = PostFx(PostConfig(vignette=0.3), 160, 120).apply(gray.copy(), 0)
    assert vig[60, 80, 0] == 128 and vig[0, 0, 0] < 128 * 0.75  # corners darker, center unchanged
    m = vignette_mask(160, 120, 0.3)
    assert m.min() == pytest.approx(0.7, abs=1e-3) and m.max() == 1.0

    warm = PostFx(PostConfig(warmth=0.1), 160, 120).apply(gray.copy(), 0)
    assert warm[60, 80, 0] > 128 > warm[60, 80, 2]

    fx = PostFx(PostConfig(grain=0.03), 160, 120, seed=2)
    g1 = fx.apply(gray.copy(), 5).astype(float)
    g2 = fx.apply(gray.copy(), 5).astype(float)
    g3 = fx.apply(gray.copy(), 6).astype(float)
    assert np.array_equal(g1, g2) and not np.array_equal(g1, g3)  # deterministic per frame index
    assert 1.0 < g1[..., 0].std() < 6.0 and abs(g1[..., 0].mean() - 128) < 0.5
    assert np.array_equal(g1[..., 3], gray[..., 3])  # alpha untouched
