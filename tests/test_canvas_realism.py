import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig
from stringart.generator.export import render_preview
from stringart.render.canvas import VIB_DURATION_S, ThreadCanvas, tangent_endpoints
from stringart.render.scene import render_static_layers

N = 48
R = 128
OPACITY = 46 / 255
THREAD = "#1d2433"
FACE = "#f7f5ef"


def _layers():  # noqa: ANN202
    cfg = SceneConfig.model_validate(
        {
            "output": {"width": 300, "height": 300},
            "background": {"type": "solid", "color": "#30302a"},
            "board": {"diameter_px": 280, "center": [150, 150], "rim_width_px": 14, "face_noise": 0.0},
            "pins": {"radius_px": 2.5, "inset_px": 6, "labels_every": 0},
        }
    )
    return render_static_layers(cfg, N, PinNumbering(), R)


def _sequence(n_lines: int = 200, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seq = [0]
    while len(seq) <= n_lines:
        j = int(rng.integers(0, N))
        if min(abs(j - seq[-1]), N - abs(j - seq[-1])) >= 5:
            seq.append(j)
    return np.array(seq)


def test_tangent_endpoints_touch_nail_flanks() -> None:
    rng = np.random.default_rng(1)
    ang = rng.uniform(0, 2 * np.pi, 40)
    pts = np.c_[200 + 180 * np.cos(ang), 200 + 180 * np.sin(ang)]
    r = 3.0
    ends = tangent_endpoints(pts, r)
    np.testing.assert_allclose(ends[0, :2], pts[0])  # free start
    np.testing.assert_allclose(ends[-1, 2:], pts[-1])  # free end
    for v in range(1, len(pts) - 1):
        arr, dep = ends[v - 1, 2:] - pts[v], ends[v, :2] - pts[v]
        u_in = (pts[v] - pts[v - 1]) / np.linalg.norm(pts[v] - pts[v - 1])
        u_out = (pts[v + 1] - pts[v]) / np.linalg.norm(pts[v + 1] - pts[v])
        assert np.linalg.norm(arr) == pytest.approx(r) and np.linalg.norm(dep) == pytest.approx(r)
        assert abs(arr @ u_in) < 1e-9 and abs(dep @ u_out) < 1e-9  # perpendicular to the thread
        assert arr @ u_out < 0 and dep @ (-u_in) < 0  # outside of the V: the nail sits inside the bend
    np.testing.assert_array_equal(tangent_endpoints(pts, 0.0)[:, :2], pts[:-1])


def test_jitter_is_bounded_and_seeded() -> None:
    layers, seq = _layers(), _sequence(400)
    plain = ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, THREAD)
    assert np.all(plain.alphas == plain.alpha)
    a = ThreadCanvas(
        layers, seq, N, PinNumbering(), OPACITY, R, THREAD, jitter=0.03, opacity_jitter=0.05, seed=3
    )
    b = ThreadCanvas(
        layers, seq, N, PinNumbering(), OPACITY, R, THREAD, jitter=0.03, opacity_jitter=0.05, seed=3
    )
    c = ThreadCanvas(
        layers, seq, N, PinNumbering(), OPACITY, R, THREAD, jitter=0.03, opacity_jitter=0.05, seed=4
    )
    np.testing.assert_array_equal(a.alphas, b.alphas)
    assert not np.array_equal(a.alphas, c.alphas)
    ratio = a.alphas / a.alpha
    assert ratio.min() >= 0.97 * 0.95 - 1e-12 and ratio.max() <= 1.03 * 1.05 + 1e-12
    assert abs(ratio.mean() - 1) < 0.01 and ratio.std() > 0.01


def _timing(n_lines: int, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    dur = np.full(n_lines, seconds)
    return np.cumsum(dur), dur


def test_vibration_wobbles_then_settles_into_the_static_result() -> None:
    layers, seq = _layers(), _sequence(30)
    kw = {"pin_radius_px": 2.5, "jitter": 0.03, "opacity_jitter": 0.05, "seed": 1}
    vib = ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, THREAD, vibration=True, **kw)
    ref = ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, THREAD, vibration=False, **kw)
    end, dur = _timing(30, 0.5)  # slow lines: 2 lines/s -> vibration on

    t = end[4] + 0.03  # line 4 was hooked 30 ms ago
    f_vib = vib.render_frame(None, 5, 0.0, t, end, dur)
    f_ref = ref.render_frame(None, 5, 0.0, t, end, dur)
    assert vib.committed == 4  # the wobbling line is not committed yet
    assert np.abs(f_vib.astype(int) - f_ref.astype(int)).max() > 10

    t = end[4] + VIB_DURATION_S + 0.01  # settled
    np.testing.assert_array_equal(
        vib.render_frame(None, 5, 0.0, t, end, dur), ref.render_frame(None, 5, 0.0, t, end, dur)
    )
    assert vib.committed == 5

    t = end[-1] + 1.0
    np.testing.assert_array_equal(
        vib.render_frame(None, 30, 0.0, t, end, dur), ref.render_frame(None, 30, 0.0, t, end, dur)
    )
    np.testing.assert_array_equal(vib.brightness, ref.brightness)  # same committed order and values


def test_no_vibration_for_fast_lines() -> None:
    layers, seq = _layers(), _sequence(30)
    vib = ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, THREAD, vibration=True)
    ref = ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, THREAD)
    end, dur = _timing(30, 0.05)  # 20 lines/s
    t = end[10] + 0.01
    np.testing.assert_array_equal(
        vib.render_frame(None, 11, 0.0, t, end, dur), ref.render_frame(None, 11, 0.0, t, end, dur)
    )


def test_realism_changes_little_versus_preview() -> None:
    seq = _sequence(600)
    layers = _layers()
    cv = ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, THREAD, pin_radius_px=2.5, jitter=0.03,
                      opacity_jitter=0.05, vibration=True, seed=0)  # fmt: skip
    frame = cv.render_frame(None, cv.num_lines)
    s = cv.size
    preview = render_preview(seq, N, PinNumbering(), OPACITY, R, THREAD, FACE, size=s).astype(float) / 255
    region = frame[cv.y0 : cv.y0 + s, cv.x0 : cv.x0 + s, :3].astype(float) / 255
    yy, xx = np.mgrid[0:s, 0:s]
    inside = (xx - (s - 1) / 2) ** 2 + (yy - (s - 1) / 2) ** 2 <= (s / 2 - s / R - 8) ** 2
    # pixel level: strands move by up to a nail radius, so pixels differ (that is the point) ...
    assert float(np.mean((region[inside] - preview[inside]) ** 2)) > 1e-4
    # ... but seen from a distance (blur ~ a few strand widths) the picture is the same
    import cv2

    def blur(im: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(im.astype(np.float32), (0, 0), 3.0)

    blurred_mse = float(np.mean((blur(region)[inside] - blur(preview)[inside]) ** 2))
    assert blurred_mse < 1e-3, blurred_mse
    assert abs(region[inside].mean() - preview[inside].mean()) < 0.01  # same overall darkness
