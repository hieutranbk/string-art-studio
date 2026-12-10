"""Pin coordinates and numbering convention (0-based internally).
Spec: docs/03 §4.1, docs/02 §4. Roadmap task 1.2.

Conventions:
- Image coordinates: x to the right, y downward; integer coordinates are pixel centers,
  so the center of an R x R image is ((R - 1) / 2, (R - 1) / 2).
- Pin i (0-based) sits at angle theta_i = start_angle + dir * 2*pi*i/N, measured in the usual
  math sense (0 = right, 90 deg = up) and mapped to (cx + r*cos(theta), cy - r*sin(theta)).
  With start_angle_deg = 270 and direction "ccw" pin 0 is at the bottom and indices grow
  counter-clockwise as seen on screen (bottom -> right -> top -> left).
- Displayed / exported label = index + first_index (default 1).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np
from numba import njit

from stringart.config import PinNumbering

Direction = Literal["ccw", "cw"]


def _dir_sign(direction: Direction) -> float:
    if direction == "ccw":
        return 1.0
    if direction == "cw":
        return -1.0
    raise ValueError(f"direction must be 'ccw' or 'cw', got {direction!r}")


def pin_angles(num_pins: int, start_angle_deg: float = 270.0, direction: Direction = "ccw") -> np.ndarray:
    """Angles (radians, math convention) of pins 0..N-1, shape (N,), float64."""
    if num_pins < 1:
        raise ValueError(f"num_pins must be >= 1, got {num_pins}")
    i = np.arange(num_pins, dtype=np.float64)
    return np.deg2rad(start_angle_deg) + _dir_sign(direction) * 2.0 * np.pi * i / num_pins


def pin_positions(
    num_pins: int,
    center: tuple[float, float],
    radius: float,
    start_angle_deg: float = 270.0,
    direction: Direction = "ccw",
) -> np.ndarray:
    """Pin (x, y) image coordinates, shape (N, 2), float64. Shared by generator and renderer."""
    theta = pin_angles(num_pins, start_angle_deg, direction)
    cx, cy = center
    xy = np.empty((num_pins, 2), dtype=np.float64)
    xy[:, 0] = cx + radius * np.cos(theta)
    xy[:, 1] = cy - radius * np.sin(theta)
    return xy


def pin_positions_for_image(
    num_pins: int,
    resolution: int,
    numbering: PinNumbering | None = None,
    margin: float = 1.0,
) -> np.ndarray:
    """Pin coordinates on the R x R working image: centered circle with r = R/2 - margin (docs/03 §4.1)."""
    numbering = numbering or PinNumbering()
    radius = resolution / 2.0 - margin
    if radius <= 0:
        raise ValueError(f"margin {margin} too large for resolution {resolution}")
    c = (resolution - 1) / 2.0
    return pin_positions(num_pins, (c, c), radius, numbering.start_angle_deg, numbering.direction)


@njit(cache=True)
def ring_distance(i: int, j: int, num_pins: int) -> int:
    """Shortest distance between pins i and j around the ring (0 .. N//2)."""
    d = abs(i - j) % num_pins
    return min(d, num_pins - d)


def index_to_label(index: int, num_pins: int, first_index: int = 1) -> int:
    """0-based internal index -> displayed/exported pin label."""
    if not 0 <= index < num_pins:
        raise ValueError(f"pin index {index} out of range [0, {num_pins - 1}]")
    return int(index) + first_index


def label_to_index(label: int, num_pins: int, first_index: int = 1) -> int:
    """Displayed/exported pin label -> 0-based internal index."""
    index = int(label) - first_index
    if not 0 <= index < num_pins:
        raise ValueError(f"pin label {label} out of range [{first_index}, {num_pins - 1 + first_index}]")
    return index


def indices_to_labels(indices: Iterable[int], num_pins: int, first_index: int = 1) -> list[int]:
    """Convert a 0-based sequence to labels (for export / display)."""
    arr = np.asarray(list(indices), dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() >= num_pins):
        bad = arr[(arr < 0) | (arr >= num_pins)][0]
        raise ValueError(f"pin index {bad} out of range [0, {num_pins - 1}]")
    return (arr + first_index).tolist()


def labels_to_indices(labels: Iterable[int], num_pins: int, first_index: int = 1) -> np.ndarray:
    """Convert labels (e.g. from a *.stringart.json / TXT) to a 0-based int64 array."""
    arr = np.asarray(list(labels), dtype=np.int64) - first_index
    if arr.size and (arr.min() < 0 or arr.max() >= num_pins):
        bad = arr[(arr < 0) | (arr >= num_pins)][0] + first_index
        raise ValueError(f"pin label {bad} out of range [{first_index}, {num_pins - 1 + first_index}]")
    return arr
