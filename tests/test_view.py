"""3/4 tilted view geometry (task 5.10, docs/04 §6.1)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from stringart.config import SceneConfig, load_scene_config
from stringart.render.view import TiltView, apply_h, local_affine

PRESET = Path("configs/scene/tilted_wood_34.yaml")


def _scene(tilt: float = 35.0, fov: float = 30.0) -> SceneConfig:
    cfg = SceneConfig.model_validate(
        {
            "output": {"width": 640, "height": 360},
            "board": {"diameter_px": 300, "center": [320, 180]},
            "hands": {"shoulder_anchors": {"right": [500, 470]}, "spool_anchor": [600, 400]},
            "view": {"tilt_deg": tilt, "fov_deg": fov},
        }
    )
    return cfg


def test_top_down_has_no_view() -> None:
    assert TiltView.from_scene(_scene(tilt=0.0)) is None


def test_board_centre_fixed_with_horizontal_scale_one() -> None:
    v = TiltView.from_scene(_scene())
    assert v is not None
    c = np.array([[320.0 + v.offset[0], 180.0 + v.offset[1]]])
    np.testing.assert_allclose(v.project(c), [[320.0, 180.0]], atol=1e-9)
    j = local_affine(v.H, tuple(c[0]))[:, :2]
    np.testing.assert_allclose(j, [[1.0, 0.0], [0.0, math.cos(math.radians(35))]], atol=1e-9)
    assert v.view_dir(tuple(c[0])) == pytest.approx((0.0, -1.0))


def test_perspective_near_side_larger() -> None:
    """A table step looks larger near the camera (bottom of the frame) than far away (top)."""
    v = TiltView.from_scene(_scene())
    near = v.unproject(np.array([[320.0, 340.0]]))[0]
    far = v.unproject(np.array([[320.0, 20.0]]))[0]
    k_near = np.linalg.det(local_affine(v.H, tuple(near))[:, :2])
    k_far = np.linalg.det(local_affine(v.H, tuple(far))[:, :2])
    assert k_near > 1.2 * k_far


def test_project_unproject_roundtrip_and_canvas_covers_screen() -> None:
    v = TiltView.from_scene(_scene())
    pts = np.array([[0.0, 0.0], [639.0, 0.0], [0.0, 359.0], [639.0, 359.0], [123.0, 45.0]])
    back = v.project(v.unproject(pts))
    np.testing.assert_allclose(back, pts, atol=1e-6)
    ground = v.unproject(pts)
    w, h = v.canvas_size
    assert (ground >= 0).all() and (ground[:, 0] < w).all() and (ground[:, 1] < h).all()
    assert w > 640 and h > 360  # the far side widens


def test_local_affine_is_first_order() -> None:
    v = TiltView.from_scene(_scene())
    p = (400.0, 300.0)
    a = local_affine(v.H, p)
    for d in ((2.0, 0.0), (0.0, 2.0), (-1.5, 1.0)):
        q = (p[0] + d[0], p[1] + d[1])
        np.testing.assert_allclose(apply_h(a, [q]), apply_h(v.H, [q]), atol=0.01)


def test_plane_scene_shifts_positions() -> None:
    cfg = _scene()
    v = TiltView.from_scene(cfg)
    plane = v.plane_scene(cfg)
    ox, oy = v.offset
    assert (plane.output.width, plane.output.height) == v.canvas_size
    assert plane.board.center == pytest.approx((320.0 + ox, 180.0 + oy))
    assert plane.hands.shoulder_anchors["right"] == pytest.approx((500.0 + ox, 470.0 + oy))
    assert plane.hands.spool_anchor == pytest.approx((600.0 + ox, 400.0 + oy))
    assert plane.view.tilt_deg == 0.0  # the plane itself is top-down


def test_board_is_an_ellipse_squashed_by_the_tilt() -> None:
    cfg = _scene()
    v = TiltView.from_scene(cfg)
    c = np.array([320.0 + v.offset[0], 180.0 + v.offset[1]])
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rim = v.project(c + 150.0 * np.stack([np.cos(a), np.sin(a)], axis=1))
    width = rim[:, 0].max() - rim[:, 0].min()
    height = rim[:, 1].max() - rim[:, 1].min()
    assert 0.75 < height / width < 0.88  # ~cos 35 = 0.82
    top, bottom = rim[:, 1].min(), rim[:, 1].max()
    assert bottom - 180.0 > 180.0 - top  # the near half is larger


def test_preset_loads_with_tilt() -> None:
    cfg = load_scene_config(PRESET)
    assert cfg.view.tilt_deg == 35.0
    v = TiltView.from_scene(cfg)
    sh = v.project(np.asarray([cfg.hands.shoulder_anchors["right"]]) + v.offset)[0]
    assert sh[1] > cfg.output.height  # the shoulder is below the frame, on the camera's side


def test_camera_pre_homography_matches_plain_warp() -> None:
    from stringart.config import PinNumbering
    from stringart.render.camera import CameraRig
    from stringart.render.scene import scene_geometry

    cfg = _scene()
    v = TiltView.from_scene(cfg)
    plane = v.plane_scene(cfg)
    geo = scene_geometry(plane, 60, PinNumbering())
    rig = CameraRig(cfg, geo, 0.0, 5.0, 6.0, project=v.project)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (v.canvas_size[1], v.canvas_size[0], 4), dtype=np.uint8)
    out = rig.apply(img, 1.0, pre=v.H)  # no camera effect configured: identity view
    np.testing.assert_array_equal(out, v.warp(img))
    bx, by = rig.board_center
    assert (bx, by) == pytest.approx((320.0, 180.0))
