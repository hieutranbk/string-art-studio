"""3/4 tilted view (task 5.10, docs/04 §6.1).

The scene yaml describes the top-down layout (output-sized pixel coordinates). With `view.tilt_deg` > 0
a pinhole camera tilted that much from the vertical looks at the board centre from the bottom of the
frame. Everything on the table (wood, board, pins, threads, shadows) is flat, so the whole flat frame
is warped onto the screen by one homography H (table plane -> screen). The table seen by the camera
is larger than the layout (the far side widens), so the flat scene is rendered on a larger *plane
canvas*: plane px = layout px + `offset`. The board centre stays where the layout puts it and keeps its
horizontal size (scale 1 there); the near side is magnified, the far side shrinks.

Camera (layout coordinates, z up, board centre P, focal length D in px = distance to P):
    C = P + D (0, sin t, cos t), looking along f = (0, -sin t, -cos t); image x = (1, 0, 0),
    image y (down) = (0, cos t, -sin t). A table point (P + (u, v), 0) maps to
    screen = P + D (u, v cos t) / (D - v sin t).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from stringart.config import SceneConfig

MAX_CANVAS = 4.0  # plane canvas side at most this x the output side
SCREEN_MARGIN = 0.03  # the plane canvas covers the screen plus this margin (handheld camera moves)


def _homography_uv(tilt_deg: float, focal: float, pivot: tuple[float, float]) -> np.ndarray:
    """3x3 table (u, v) relative to the pivot -> screen px."""
    t = math.radians(tilt_deg)
    s, c = math.sin(t), math.cos(t)
    fx, fy = pivot
    return np.array(
        [
            [focal, -fx * s, fx * focal],
            [0.0, focal * c - fy * s, fy * focal],
            [0.0, -s, focal],
        ]
    )


def apply_h(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography (or a 2x3 affine) to (N, 2) points."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if m.shape == (2, 3):
        return pts @ m[:, :2].T + m[:, 2]
    q = pts @ m[:, :2].T + m[:, 2]
    return q[:, :2] / q[:, 2:3]


def to3(m: np.ndarray) -> np.ndarray:
    """2x3 affine or 3x3 matrix -> 3x3."""
    return m if m.shape == (3, 3) else np.vstack([m, [0.0, 0.0, 1.0]])


def local_affine(m: np.ndarray, p: tuple[float, float]) -> np.ndarray:
    """2x3 affine approximating the 3x3 homography `m` around the point p (first order)."""
    if m.shape == (2, 3):
        return m
    x, y = float(p[0]), float(p[1])
    w = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    sx = (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / w
    sy = (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / w
    lin = np.array(
        [
            [(m[0, 0] - sx * m[2, 0]) / w, (m[0, 1] - sx * m[2, 1]) / w],
            [(m[1, 0] - sy * m[2, 0]) / w, (m[1, 1] - sy * m[2, 1]) / w],
        ]
    )
    return np.hstack([lin, (np.array([sx, sy]) - lin @ np.array([x, y]))[:, None]])


@dataclass(frozen=True)
class TiltView:
    """The tilted camera of a scene: plane canvas and table-plane homography."""

    tilt_deg: float
    focal_px: float
    pivot: tuple[float, float]  # board centre, layout px (also its screen position)
    offset: tuple[float, float]  # plane canvas px = layout px + offset
    canvas_size: tuple[int, int]
    out_size: tuple[int, int]
    H: np.ndarray  # 3x3 plane canvas px -> screen px

    @classmethod
    def from_scene(cls, cfg: SceneConfig) -> TiltView | None:
        """The scene's tilted view, None for a top-down scene (view.tilt_deg = 0)."""
        v = cfg.view
        if v.tilt_deg <= 0:
            return None
        w, h = cfg.output.width, cfg.output.height
        focal = (h / 2.0) / math.tan(math.radians(v.fov_deg) / 2.0)
        pivot = (float(cfg.board.center[0]), float(cfg.board.center[1]))
        huv = _homography_uv(v.tilt_deg, focal, pivot)
        # layout px -> (u, v)
        to_uv = np.array([[1.0, 0.0, -pivot[0]], [0.0, 1.0, -pivot[1]], [0.0, 0.0, 1.0]])
        h_layout = huv @ to_uv
        mx, my = SCREEN_MARGIN * w, SCREEN_MARGIN * h
        corners = np.array([[-mx, -my], [w + mx, -my], [-mx, h + my], [w + mx, h + my]])
        ground = apply_h(np.linalg.inv(h_layout), corners)
        pts = np.vstack([ground, [[0.0, 0.0], [w, h]]])
        lo = np.maximum(np.floor(pts.min(axis=0)), [-(MAX_CANVAS - 1) / 2 * w, -(MAX_CANVAS - 1) / 2 * h])
        hi = np.minimum(np.ceil(pts.max(axis=0)), [(MAX_CANVAS + 1) / 2 * w, (MAX_CANVAS + 1) / 2 * h])
        offset = (float(-lo[0]), float(-lo[1]))
        size = tuple(int(v) + int(v) % 2 for v in (hi[0] - lo[0], hi[1] - lo[1]))  # even (video sizes)
        shift = np.array([[1.0, 0.0, -offset[0]], [0.0, 1.0, -offset[1]], [0.0, 0.0, 1.0]])
        return cls(float(v.tilt_deg), focal, pivot, offset, size, (w, h), h_layout @ shift)

    # ------------------------------------------------------------ geometry

    def project(self, pts: np.ndarray) -> np.ndarray:
        """Plane canvas px -> screen px, (N, 2)."""
        return apply_h(self.H, pts)

    def project3(self, pts: np.ndarray, heights: np.ndarray) -> np.ndarray:
        """Plane canvas px raised by `heights` px above the table -> screen px (true perspective)."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        hz = np.asarray(heights, np.float64).reshape(-1)
        t = math.radians(self.tilt_deg)
        s, c, d = math.sin(t), math.cos(t), self.focal_px
        u = pts[:, 0] - self.offset[0] - self.pivot[0]
        v = pts[:, 1] - self.offset[1] - self.pivot[1]
        den = d - v * s - hz * c
        return np.stack([self.pivot[0] + d * u / den, self.pivot[1] + d * (v * c - hz * s) / den], axis=1)

    def unproject(self, pts: np.ndarray) -> np.ndarray:
        """Screen px -> plane canvas px, (N, 2)."""
        return apply_h(np.linalg.inv(self.H), pts)

    @property
    def nadir(self) -> tuple[float, float]:
        """Plane canvas point below the camera."""
        t = math.radians(self.tilt_deg)
        return (
            self.pivot[0] + self.offset[0],
            self.pivot[1] + self.offset[1] + self.focal_px * math.sin(t),
        )

    def view_dir(self, p: tuple[float, float]) -> tuple[float, float]:
        """Horizontal direction of the camera ray through the plane point p (away from the camera),
        plane canvas axes; (0, -1) at the board centre."""
        nx, ny = self.nadir
        dx, dy = p[0] - nx, p[1] - ny
        d = math.hypot(dx, dy) or 1.0
        return (dx / d, dy / d)

    # ------------------------------------------------------------ scene

    def plane_scene(self, cfg: SceneConfig) -> SceneConfig:
        """The scene laid out on the plane canvas: output size = canvas, positions shifted."""
        ox, oy = self.offset

        def sh(p: tuple[float, float]) -> tuple[float, float]:
            return (p[0] + ox, p[1] + oy)

        h = cfg.hands
        return cfg.model_copy(
            update={
                "output": cfg.output.model_copy(
                    update={"width": self.canvas_size[0], "height": self.canvas_size[1]}
                ),
                "board": cfg.board.model_copy(update={"center": sh(cfg.board.center)}),
                "hands": h.model_copy(
                    update={
                        "shoulder_anchors": {k: sh(v) for k, v in h.shoulder_anchors.items()},
                        "spool_anchor": sh(h.spool_anchor),
                    }
                ),
                "view": cfg.view.model_copy(update={"tilt_deg": 0.0}),
            }
        )

    def warp(
        self, plane: np.ndarray, out: np.ndarray | None = None, m: np.ndarray | None = None
    ) -> np.ndarray:
        """Plane canvas image -> screen (warpPerspective by H, or by `m` when given)."""
        return cv2.warpPerspective(
            plane,
            self.H if m is None else m,
            self.out_size,
            dst=out,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


def scaled_homography(m: np.ndarray, src_scale: float, dst_scale: float) -> np.ndarray:
    """`m` for a source drawn at `src_scale` x and a destination at `dst_scale` x resolution."""
    s_in = np.diag([1.0 / src_scale, 1.0 / src_scale, 1.0])
    s_out = np.diag([dst_scale, dst_scale, 1.0])
    return s_out @ m @ s_in
