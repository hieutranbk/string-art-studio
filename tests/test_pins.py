import numpy as np
import pytest

from stringart.config import PinNumbering
from stringart.geometry.pins import (
    index_to_label,
    indices_to_labels,
    label_to_index,
    labels_to_indices,
    pin_angles,
    pin_positions,
    pin_positions_for_image,
    ring_distance,
)

R = 128


def _rel(xy: np.ndarray, resolution: int = R) -> np.ndarray:
    """Offsets from image center with y flipped to point up."""
    c = (resolution - 1) / 2.0
    return np.stack([xy[:, 0] - c, c - xy[:, 1]], axis=1)


def test_evenly_spaced_on_circle() -> None:
    n = 200
    xy = pin_positions_for_image(n, R)
    assert xy.shape == (n, 2) and xy.dtype == np.float64
    rel = _rel(xy)
    np.testing.assert_allclose(np.hypot(rel[:, 0], rel[:, 1]), R / 2 - 1.0)
    gaps = np.hypot(*(np.roll(xy, -1, axis=0) - xy).T)
    np.testing.assert_allclose(gaps, gaps[0])


def test_inside_image() -> None:
    xy = pin_positions_for_image(360, 64)
    assert xy.min() >= 0 and xy.max() <= 63


def test_default_numbering_matches_reference_board() -> None:
    """Label 1 at the bottom, counter-clockwise: 50 ~right, 100 ~top, 150 ~left (docs/02 §4)."""
    n = 200
    rel = _rel(pin_positions_for_image(n, R))
    r = R / 2 - 1

    def at(label: int) -> np.ndarray:
        return rel[label_to_index(label, n)]

    np.testing.assert_allclose(at(1), [0, -r], atol=1e-9)  # bottom (y up in rel)
    tol = r * np.sin(np.deg2rad(2 * 360 / n))  # within two pin steps
    np.testing.assert_allclose(at(51), [r, 0], atol=1e-9)
    np.testing.assert_allclose(at(50), [r, 0], atol=tol)
    np.testing.assert_allclose(at(100), [0, r], atol=tol)
    np.testing.assert_allclose(at(150), [-r, 0], atol=tol)
    np.testing.assert_allclose(at(200), [0, -r], atol=tol)
    # counter-clockwise on screen: label 2 is right of label 1 (bottom moving toward right)
    assert at(2)[0] > at(1)[0]


def test_clockwise_mirrors_ccw() -> None:
    n = 120
    ccw = _rel(pin_positions_for_image(n, R))
    cw = _rel(pin_positions_for_image(n, R, PinNumbering(direction="cw")))
    np.testing.assert_allclose(cw[:, 0], -ccw[:, 0], atol=1e-9)
    np.testing.assert_allclose(cw[:, 1], ccw[:, 1], atol=1e-9)


def test_start_angle() -> None:
    rel = _rel(pin_positions_for_image(8, R, PinNumbering(start_angle_deg=90)))
    r = R / 2 - 1
    np.testing.assert_allclose(rel[0], [0, r], atol=1e-9)  # top
    np.testing.assert_allclose(rel[2], [-r, 0], atol=1e-9)  # ccw quarter turn -> left


def test_pin_positions_generic_center_radius() -> None:
    xy = pin_positions(4, (540.0, 1060.0), 450.0)
    np.testing.assert_allclose(xy, [[540, 1510], [990, 1060], [540, 610], [90, 1060]], atol=1e-9)


def test_pin_angles_errors() -> None:
    with pytest.raises(ValueError):
        pin_angles(0)
    with pytest.raises(ValueError):
        pin_angles(10, direction="left")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "i, j, n, expected",
    [(0, 0, 200, 0), (0, 1, 200, 1), (0, 199, 200, 1), (10, 110, 200, 100), (5, 190, 200, 15), (3, 1, 7, 2)],
)
def test_ring_distance(i: int, j: int, n: int, expected: int) -> None:
    assert ring_distance(i, j, n) == expected
    assert ring_distance(j, i, n) == expected


def test_label_conversion_roundtrip() -> None:
    n = 200
    assert index_to_label(0, n) == 1
    assert index_to_label(199, n) == 200
    assert label_to_index(1, n) == 0
    assert label_to_index(200, n) == 199
    assert index_to_label(0, n, first_index=0) == 0
    seq = [0, 86, 11, 142, 55, 199]
    labels = indices_to_labels(seq, n)
    assert labels == [1, 87, 12, 143, 56, 200]
    np.testing.assert_array_equal(labels_to_indices(labels, n), seq)
    assert indices_to_labels([], n) == []


@pytest.mark.parametrize("label", [0, 201, -3])
def test_label_out_of_range(label: int) -> None:
    with pytest.raises(ValueError, match="out of range"):
        label_to_index(label, 200)
    with pytest.raises(ValueError, match="out of range"):
        labels_to_indices([1, label], 200)


def test_index_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range"):
        index_to_label(200, 200)
    with pytest.raises(ValueError, match="out of range"):
        indices_to_labels([0, -1], 200)
