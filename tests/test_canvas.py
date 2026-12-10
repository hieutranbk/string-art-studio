from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig
from stringart.generator.darkness import linear_to_srgb, render_brightness
from stringart.generator.export import render_preview
from stringart.generator.preprocess import PIN_MARGIN_PX
from stringart.geometry.pins import pin_positions_for_image
from stringart.render.canvas import ThreadCanvas, encode_srgb_u8
from stringart.render.scene import alpha_over, build_static_layers, render_static_layers, scene_geometry

N = 48
R = 128
OPACITY = 46 / 255
THREAD = "#1d2433"
FACE = "#f7f5ef"


def _scene(**board: object) -> SceneConfig:
    b = {
        "diameter_px": 260,
        "center": [160.3, 150.6],
        "rim_width_px": 16,
        "face_noise": 0.0,
        "face_color": FACE,
    }
    b.update(board)
    return SceneConfig.model_validate(
        {
            "output": {"width": 320, "height": 300},
            "background": {"type": "solid", "color": "#30302a"},
            "board": b,
            "pins": {"radius_px": 2.0, "inset_px": 5, "labels_every": 0},
        }
    )


def _sequence(n_lines: int = 300, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seq = [0]
    while len(seq) <= n_lines:
        j = int(rng.integers(0, N))
        if min(abs(j - seq[-1]), N - abs(j - seq[-1])) >= 4:
            seq.append(j)
    return np.array(seq)


def _canvas(seq: np.ndarray, **board: object) -> ThreadCanvas:
    layers = render_static_layers(_scene(**board), N, PinNumbering(), R)
    return ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, THREAD)


def test_geometry_is_preview_aligned() -> None:
    geo = scene_geometry(_scene(), N, PinNumbering(), R)
    x0, y0, s = geo.thread_box
    target = 130 - 16 - 5
    assert abs((s / 2 - s / R) - target) < 0.5  # pin circle close to the configured radius
    local = pin_positions_for_image(N, s, PinNumbering(), margin=PIN_MARGIN_PX * s / R)
    np.testing.assert_allclose(geo.pins_xy, local + [x0, y0], atol=1e-9)
    assert abs(geo.center[0] - 160.3) <= 0.5 and abs(geo.center[1] - 150.6) <= 0.5
    assert geo.pin_circle_radius == pytest.approx(s / 2 - s / R)


def test_incremental_commits_are_bitwise_identical_to_full_render() -> None:
    seq = _sequence()
    cv = _canvas(seq)
    for k in (0, 1, 7, 7, 150, 299, 10_000):
        cv.commit_to(k)
    assert cv.committed == cv.num_lines == 300
    full = render_brightness(cv.pins_local, seq, cv.size, cv.alpha)
    np.testing.assert_array_equal(cv.brightness.reshape(cv.size, cv.size), full)
    with pytest.raises(ValueError, match="append-only"):
        cv.commit_to(10)


def test_last_frame_matches_generator_preview() -> None:
    seq = _sequence()
    cv = _canvas(seq)
    cv.commit_to(cv.num_lines)
    frame = cv.compose()
    s = cv.size
    preview = render_preview(seq, N, PinNumbering(), OPACITY, R, THREAD, FACE, size=s)
    region = frame[cv.y0 : cv.y0 + s, cv.x0 : cv.x0 + s, :3].astype(np.float64) / 255
    # compare inside the pin circle, away from nail heads (drawn above the threads)
    yy, xx = np.mgrid[0:s, 0:s]
    inside = (xx - (s - 1) / 2) ** 2 + (yy - (s - 1) / 2) ** 2 <= (s / 2 - s / R - 4) ** 2
    mse = float(np.mean((region[inside] - preview[inside] / 255.0) ** 2))
    assert mse < 1e-3
    assert mse < 1e-5  # in practice only LUT rounding differs
    # thread-only composite (no nail heads) matches within the board face up to LUT rounding
    face = (xx - (s - 1) / 2) ** 2 + (yy - (s - 1) / 2) ** 2 <= (s / 2) ** 2
    assert np.abs(cv.thread_rgb()[face].astype(int) - preview[face].astype(int)).max() <= 1


def test_face_noise_still_within_tolerance() -> None:
    seq = _sequence()
    cv = _canvas(seq, face_noise=0.008)
    cv.commit_to(cv.num_lines)
    s = cv.size
    preview = (
        render_preview(seq, N, PinNumbering(), OPACITY, R, THREAD, FACE, size=s).astype(np.float64) / 255
    )
    region = cv.thread_rgb().astype(np.float64) / 255
    yy, xx = np.mgrid[0:s, 0:s]
    face = (xx - (s - 1) / 2) ** 2 + (yy - (s - 1) / 2) ** 2 <= (s / 2) ** 2  # box corners show the table
    assert float(np.mean((region[face] - preview[face]) ** 2)) < 1e-3


def test_static_pixels_untouched_and_pins_on_top() -> None:
    cv = _canvas(_sequence(50))
    empty = cv.compose()
    layers = cv.layers
    np.testing.assert_array_equal(empty, alpha_over(layers.below, layers.pins))  # no threads yet
    cv.commit_to(cv.num_lines)
    frame = cv.compose()
    outside = np.ones(frame.shape[:2], bool)
    outside[cv.y0 : cv.y0 + cv.size, cv.x0 : cv.x0 + cv.size] = False
    np.testing.assert_array_equal(frame[outside], empty[outside])
    # nail heads stay opaque brass over the threads
    x, y = layers.geometry.pins_xy[0]
    assert np.array_equal(frame[int(round(y)), int(round(x))], empty[int(round(y)), int(round(x))])
    # out buffer reuse gives the same frame
    buf = np.zeros_like(frame)
    assert cv.compose(buf) is buf and np.array_equal(buf, frame)


def test_errors_and_warnings() -> None:
    layers_no_r = build_static_layers(_scene(), N, PinNumbering())
    with pytest.raises(ValueError, match="generator resolution"):
        ThreadCanvas(layers_no_r, [0, 5], N, PinNumbering(), OPACITY, R, THREAD)
    layers = build_static_layers(_scene(), N, PinNumbering(), R)
    with pytest.raises(ValueError, match="0-based"):
        ThreadCanvas(layers, [0, N], N, PinNumbering(), OPACITY, R, THREAD)
    with pytest.warns(UserWarning, match="alpha_render"):
        ThreadCanvas(layers, [0, 5], N, PinNumbering(), 0.9, R, THREAD)


def test_encode_lut_close_to_exact() -> None:
    v = np.linspace(0, 1, 100_001, dtype=np.float32)
    exact = np.rint(linear_to_srgb(v) * 255)
    assert np.abs(encode_srgb_u8(v).astype(int) - exact.astype(int)).max() <= 1


@pytest.mark.slow
def test_video_last_frame_matches_preview(tmp_path: Path) -> None:
    import subprocess

    from stringart.render.encoder import VideoEncoder, find_ffmpeg

    seq = _sequence(200)
    cv = _canvas(seq)
    w, h = cv.layers.below.shape[1], cv.layers.below.shape[0]
    path = tmp_path / "v.mp4"
    with VideoEncoder(path, w, h, fps=10, crf=12) as enc:
        for k in np.linspace(0, cv.num_lines, 6).round().astype(int):
            cv.commit_to(int(k))
            enc.write(cv.compose())
    vf = "select=eq(n\,5),scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int"
    raw = subprocess.run(
        [find_ffmpeg(), "-v", "error", "-i", str(path), "-vf", vf, "-frames:v", "1", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    last = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    s = cv.size
    preview = (
        render_preview(seq, N, PinNumbering(), OPACITY, R, THREAD, FACE, size=s).astype(np.float64) / 255
    )
    region = last[cv.y0 : cv.y0 + s, cv.x0 : cv.x0 + s].astype(np.float64) / 255
    yy, xx = np.mgrid[0:s, 0:s]
    inside = (xx - (s - 1) / 2) ** 2 + (yy - (s - 1) / 2) ** 2 <= (s / 2 - s / R - 4) ** 2
    assert float(np.mean((region[inside] - preview[inside]) ** 2)) < 1e-3  # incl. H.264 + yuv420p loss
