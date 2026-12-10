import math

import numpy as np
import pytest

from stringart.generator.darkness import compose_rgb, hex_to_linear_rgb
from stringart.generator.metrics import compute_metrics, error_map, thread_length_m, viewed
from stringart.generator.preprocess import Target, circle_mask

R = 48


def _target(d: np.ndarray) -> Target:
    mask = circle_mask(R)
    return Target(np.where(mask, d, 0).astype(np.float32), mask.astype(np.float32), mask, (0, 0, R))


def _blobs() -> np.ndarray:
    yy, xx = np.mgrid[0:R, 0:R]
    return (0.8 * np.exp(-((xx - 18) ** 2 + (yy - 20) ** 2) / 40.0)).astype(np.float32)


def test_perfect_result_scores_best() -> None:
    t = _target(_blobs())
    m = compute_metrics(t, 1.0 - t.darkness)
    assert m.mse == pytest.approx(0.0, abs=1e-12)
    assert m.ssim == pytest.approx(1.0, abs=1e-6)
    assert error_map(t, 1.0 - t.darkness).max() == pytest.approx(0.0, abs=1e-6)


def test_worse_result_scores_worse() -> None:
    t = _target(_blobs())
    good = compute_metrics(t, 1.0 - 0.9 * t.darkness)
    blank = compute_metrics(t, np.ones((R, R)))
    assert 0 < good.mse < blank.mse
    assert blank.ssim < good.ssim <= 1.0


def test_importance_weights_mse() -> None:
    d = _blobs()
    t = _target(d)
    w_left = t.importance.copy()
    w_left[:, R // 2 :] = 0
    t_left = Target(t.darkness, w_left, t.mask, t.crop)
    result = np.ones((R, R))  # misses the blob, which sits on the left
    assert compute_metrics(t_left, result).mse > compute_metrics(t, result).mse


def test_viewed_is_srgb_and_blurred() -> None:
    img = np.zeros((R, R))
    img[:, R // 2 :] = 1.0
    v = viewed(img)
    assert v[0, 0] == pytest.approx(0.0, abs=1e-3) and v[0, -1] == pytest.approx(1.0, abs=1e-3)
    assert 0 < v[0, R // 2] < 1  # edge blurred
    assert viewed(np.full((4, 4), 0.214041), sigma=0)[0, 0] == pytest.approx(0.5, abs=1e-4)


def test_thread_length() -> None:
    # N=4: pins 0 and 2 are opposite -> chord = diameter; 0->1 is a quarter chord d*sin(pi/4)
    assert thread_length_m([0], 4, 500, 1.5) == 0.0
    assert thread_length_m([0, 2], 4, 500, 1.5) == pytest.approx((500 + math.pi * 0.75) / 1000)
    expected = 500 * math.sin(math.pi / 4) + 500 + 2 * math.pi * 0.75
    assert thread_length_m([0, 1, 3], 4, 500, 1.5) == pytest.approx(expected / 1000)


def test_compose_rgb_endpoints() -> None:
    b = np.array([[1.0, 0.0]])
    rgb = compose_rgb(b, "#1d2433", "#f7f5ef")
    assert tuple(rgb[0, 0]) == (0xF7, 0xF5, 0xEF)
    assert tuple(rgb[0, 1]) == (0x1D, 0x24, 0x33)
    with pytest.raises(ValueError):
        hex_to_linear_rgb("red")


def test_face_ssim_only_with_faces() -> None:
    t = _target(_blobs())
    assert compute_metrics(t, np.ones((R, R))).face_ssim is None
    tf = Target(t.darkness, t.importance, t.mask, t.crop, faces=((8, 10, 20, 20),))
    perfect = compute_metrics(tf, 1.0 - tf.darkness)
    assert perfect.face_ssim == pytest.approx(1.0, abs=1e-6)
    blank = compute_metrics(tf, np.ones((R, R)))
    assert blank.face_ssim < 0.9
