import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from stringart.cli import app
from stringart.config import PinNumbering, SceneConfig
from stringart.generator.darkness import hex_to_linear_rgb, linear_to_srgb, srgb_to_linear
from stringart.render import draw_hand_layers
from stringart.render.canvas import ThreadCanvas
from stringart.render.hand import HandAnimator, apply_affine, free_thread_points, load_hand_set
from stringart.render.scene import build_static_layers
from stringart.render.timeline import build_timeline

ROOT = Path(__file__).resolve().parents[1]
SET_DIR = ROOT / "assets" / "hands" / "young_female"
N, R = 48, 64


def _scene(**thread: object) -> SceneConfig:
    return SceneConfig.model_validate(
        {
            "output": {"width": 320, "height": 240, "fps": 20},
            "background": {"type": "solid", "color": "#e0dcd4"},
            "board": {"diameter_px": 200, "center": [160, 120], "rim_width_px": 12, "face_noise": 0.0},
            "pins": {"radius_px": 1.6, "inset_px": 4, "labels_every": 0},
            "thread": {"color": "#1d2433", "tangent_offset": True, "free_end_to_spool": True, **thread},
            "hands": {
                "enabled": True,
                "sprites_dir": str(ROOT / "assets" / "hands"),
                "shoulder_anchors": {"right": [400.0, 320.0]},
                "spool_anchor": [360.0, 280.0],
                "wrap_radius_px": 4.0,
                "style": {"nails": "classic_red"},
            },
            "timing": {"intro_s": 0.3, "outro_s": 0.3, "target_duration_s": 4, "speed_profile": "constant"},
        }
    )


def _setup(scene: SceneConfig, lines: int = 12):
    rng = np.random.default_rng(0)
    seq = [0]
    while len(seq) < lines + 1:
        p = int(rng.integers(N))
        if abs(p - seq[-1]) > 5:
            seq.append(p)
    seq = np.array(seq)
    layers = build_static_layers(scene, N, PinNumbering(), R)
    canvas = ThreadCanvas(
        layers, seq, N, PinNumbering(), 0.3, R, "#1d2433", pin_radius_px=scene.pins.radius_px
    )
    tl = build_timeline(canvas.num_lines, scene.timing, scene.output.fps)
    anim = HandAnimator(
        scene.hands,
        layers.geometry,
        (scene.output.width, scene.output.height),
        seq,
        tl.line_start,
        tl.line_end,
        sprites=load_hand_set(SET_DIR),
    )
    return seq, layers, canvas, tl, anim


def test_hand_and_thread_layer_use_the_same_pins() -> None:
    seq, layers, canvas, _, anim = _setup(_scene())
    for p in range(N):
        assert canvas.pin_frame(p) == pytest.approx(tuple(layers.geometry.pins_xy[p]), abs=1e-9)


def test_taut_thread_always_joins_the_last_pin_and_the_fingertip() -> None:
    seq, _, canvas, tl, anim = _setup(_scene())
    ox, oy = canvas.x0, canvas.y0
    checked = 0
    for f in range(tl.n_frames):
        t = tl.frame_time(f)
        st, pl = anim.place(t)
        path = canvas.taut_path(st.line, st.xy, wrapping=st.phase == "wrap")
        assert math.dist(path[-1], st.xy) <= 0.5
        if 0 <= st.line < canvas.num_lines:
            e = canvas.path_ends[st.line]
            assert math.dist(path[0], (e[0] + ox, e[1] + oy)) < 1e-9  # departure contact of the hooked pin
            # the hooked pin is the last committed one: line st.line starts where line st.line-1 ended
            assert st.line == int(tl.committed[f])
            if st.phase == "wrap":
                assert math.dist(path[1], (e[2] + ox, e[3] + oy)) < 1e-9  # folds at the target pin
        if st.prev_pose is None:  # no cross-fade: the drawn sprite's fingertip is the thread end
            spr = anim.rig.sprite(pl.side, pl.pose)
            assert math.dist(apply_affine(pl.matrix, spr.fingertip), path[-1]) <= 0.5
            checked += 1
    assert checked > tl.n_frames // 2


def test_draw_strand_uses_the_darkness_model() -> None:
    _, layers, canvas, _, _ = _setup(_scene())
    frame = layers.compose().copy()
    y = 10  # on the table, outside the thread box
    before = frame[y, 40:60, :3].copy()
    canvas.draw_strand(frame, np.array([[30.0, y], [70.0, y]]), 0.5)
    lin = srgb_to_linear(before.astype(np.float32) / 255.0) * 0.5 + hex_to_linear_rgb("#1d2433") * 0.5
    expect = np.rint(linear_to_srgb(lin) * 255)
    assert np.abs(frame[y, 40:60, :3].astype(int) - expect).max() <= 1
    assert (frame[y - 3, 40:60] == layers.compose()[y - 3, 40:60]).all()  # nothing else touched


def test_free_thread_bows_to_the_spool() -> None:
    pts = free_thread_points((100.0, 100.0), (300.0, 100.0), slack=1.0)
    assert pts[0] == pytest.approx((100, 100)) and pts[-1] == pytest.approx((300, 100))
    assert abs(pts[:, 1] - 100).max() == pytest.approx(0.10 * 200, rel=0.02)
    taut = free_thread_points((100.0, 100.0), (300.0, 100.0), slack=0.0)
    assert abs(taut[:, 1] - 100).max() < abs(pts[:, 1] - 100).max()


def test_hand_layers_draw_thread_under_the_hand() -> None:
    scene = _scene()
    seq, layers, canvas, tl, anim = _setup(scene)
    f = int(np.searchsorted(tl.line_start, 0.0)) + int(tl.line_start[3] * tl.fps) + 2
    t = tl.frame_time(f)
    frame = np.empty_like(layers.below)
    canvas.render_frame(frame, int(tl.committed[f]), 0.0, t, tl.line_end, tl.line_durations)
    plain = frame.copy()
    draw_hand_layers(frame, canvas, anim, scene, t)
    st, pl = anim.place(t)  # same t again: filter unchanged in time
    path = canvas.taut_path(st.line, st.xy)
    mid = (path[0] + path[-1]) / 2
    x, yv = int(round(mid[0])), int(round(mid[1]))
    win = (slice(yv - 1, yv + 2), slice(x - 1, x + 2))
    assert frame[win][..., :3].astype(int).sum() < plain[win][..., :3].astype(int).sum()  # thread drawn
    changed = np.abs(frame.astype(int) - plain.astype(int)).max(axis=2) > 0
    assert changed[:, 300:].any()  # free thread / arm reach the right side (spool, shoulder)


@pytest.mark.slow
def test_cli_render_with_hands(tmp_path: Path) -> None:
    import yaml
    from PIL import Image

    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image

    scene = tmp_path / "scene.yaml"
    data = _scene().model_dump(mode="json")
    data["timing"].update({"outro_s": 2.5, "target_duration_s": 6})
    scene.write_text(yaml.safe_dump(data), encoding="utf-8")
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    cfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=40, recent_pins_window=3,
                          preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    seq_file = generate_from_image(img, cfg, tmp_path).paths.json
    out = tmp_path / "clip.mp4"
    r = CliRunner().invoke(app, ["render", str(seq_file), "-s", str(scene), "-o", str(out)])
    assert r.exit_code == 0, r.output
    assert out.stat().st_size > 1000
    assert "hands" not in r.output.replace(str(tmp_path), "")  # no "not rendered yet" note for hands


def test_polyline_joints_are_not_darkened_twice() -> None:
    _, layers, canvas, _, _ = _setup(_scene())
    one, two = layers.compose().copy(), layers.compose().copy()
    canvas.draw_strand(one, np.array([[20.0, 10.3], [120.0, 10.3]]), 0.6)
    canvas.draw_strand(two, np.array([[20.0, 10.3], [70.0, 10.3], [120.0, 10.3]]), 0.6)
    assert np.abs(one.astype(int) - two.astype(int)).max() <= 1
