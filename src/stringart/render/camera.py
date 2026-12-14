"""Intro zoom/pan, handheld noise, outro push-in. Spec: docs/04 §6. Roadmap task 2.7.

A `View` says which world point (1x frame coordinates) is at the frame center, with what zoom and
rotation. `CameraRig.apply` warps the rendered frame accordingly (cv2.warpAffine). For the zoomed
intro, the static scene is pre-rendered at `intro_zoom` x resolution so the close-up stays sharp
(docs/04 §6); no thread is drawn during the intro, so that sharp source is the whole picture.

Tilted views (task 5.10): the views live in screen space (the flat frame after the table-plane
homography); `project` maps plane points (rim, board centre) to it, and `apply(..., pre=H)` warps the
plane canvas through H and the view in one `warpPerspective`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from stringart.config import SceneConfig
from stringart.render.scene import SceneGeometry

HANDHELD_FREQS_HZ = (0.13, 0.29, 0.47)  # slow drift, a few incommensurate components
HANDHELD_RAMP_S = 0.6  # handheld motion fades in after the intro
HIRES_MIN_ZOOM = 1.25  # below this zoom the normal 1x frame is upsampled instead


def ease_in_out(x: float) -> float:
    """Cubic ease-in-out on [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


@dataclass(frozen=True)
class View:
    """Camera state: world point at the frame center, zoom, rotation (degrees, + = counter-clockwise)."""

    cx: float
    cy: float
    zoom: float = 1.0
    rot_deg: float = 0.0


class CameraRig:
    """Camera path over the video (intro, drawing, outro) and the frame warp."""

    def __init__(
        self,
        cfg: SceneConfig,
        geometry: SceneGeometry,
        intro_s: float,
        draw_end_s: float,
        duration_s: float,
        seed: int = 0,
        focus_deg: float | None = None,
        project: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        """`focus_deg` overrides camera.intro_focus_deg (the hand's first pin, docs/04 §5.1).
        `project`: plane -> screen points (tilted views); `geometry` is then on the plane canvas."""
        self.cfg = cfg.camera
        self.focus_deg = cfg.camera.intro_focus_deg if focus_deg is None else float(focus_deg)
        self.w, self.h = cfg.output.width, cfg.output.height
        self.frame_center = ((self.w - 1) / 2.0, (self.h - 1) / 2.0)
        self._project = project
        self._plane_center = geometry.center
        self.board_center = (
            geometry.center if project is None else tuple(float(v) for v in project(geometry.center)[0])
        )
        self.rim_radius = (geometry.pin_circle_radius + geometry.outer_radius) / 2.0
        self.intro_s = intro_s
        self.draw_end_s = draw_end_s
        self.duration_s = duration_s
        rng = np.random.default_rng(seed)
        self._phase = rng.uniform(0, 2 * np.pi, size=(3, len(HANDHELD_FREQS_HZ)))
        self._weights = np.array([1.0, 0.6, 0.35]) / (1.0 + 0.6 + 0.35)  # |sum| <= 1 -> amplitude bound
        c = self.cfg
        rot_px = math.sin(math.radians(c.handheld_rot_deg)) * math.hypot(self.w, self.h) / 2
        # overscan so that handheld moves never reveal the frame border
        self.overscan = (
            1.0 + 2.0 * (c.handheld_noise_px + rot_px + 1.0) / min(self.w, self.h)
            if (c.handheld_noise_px > 0 or c.handheld_rot_deg > 0)
            else 1.0
        )
        self._hires: np.ndarray | None = None
        self._hires_scale = 1.0

    @property
    def enabled(self) -> bool:
        """False when every camera effect is off (frames are passed through)."""
        c = self.cfg
        return c.intro_zoom > 1 or c.outro_push_in > 1 or c.handheld_noise_px > 0 or c.handheld_rot_deg > 0

    # ------------------------------------------------------------ path

    def _rim_point(self, deg: float) -> tuple[float, float]:
        a = math.radians(deg)
        c = self._plane_center
        p = (c[0] + self.rim_radius * math.cos(a), c[1] - self.rim_radius * math.sin(a))
        if self._project is None:
            return p
        q = self._project(np.asarray([p], float))[0]
        return (float(q[0]), float(q[1]))

    def _handheld(self, t: float) -> tuple[float, float, float]:
        c = self.cfg
        if c.handheld_noise_px <= 0 and c.handheld_rot_deg <= 0:
            return 0.0, 0.0, 0.0
        ramp = ease_in_out((t - self.intro_s) / HANDHELD_RAMP_S) if self.intro_s > 0 else 1.0
        s = np.sin(2 * np.pi * np.asarray(HANDHELD_FREQS_HZ) * t + self._phase) @ self._weights
        return (
            ramp * c.handheld_noise_px * s[0],
            ramp * c.handheld_noise_px * s[1],
            ramp * c.handheld_rot_deg * s[2],
        )

    def _clamp(self, cx: float, cy: float, zoom: float, rot_deg: float) -> tuple[float, float]:
        """Keep the (rotated) view inside the 1x frame so no border is revealed."""
        a = math.radians(rot_deg)
        ca, sa = abs(math.cos(a)), abs(math.sin(a))
        hw = (self.w / 2 * ca + self.h / 2 * sa) / zoom
        hh = (self.w / 2 * sa + self.h / 2 * ca) / zoom
        lo_x, hi_x = hw - 0.5, self.w - hw - 0.5
        lo_y, hi_y = hh - 0.5, self.h - hh - 0.5
        fx, fy = self.frame_center
        x = fx if lo_x > hi_x else min(max(cx, lo_x), hi_x)
        y = fy if lo_y > hi_y else min(max(cy, lo_y), hi_y)
        return x, y

    def view(self, t: float) -> View:
        """Camera view at time t (seconds)."""
        c = self.cfg
        fx, fy = self.frame_center
        cx, cy, zoom = fx, fy, 1.0
        if c.intro_zoom > 1 and t < self.intro_s:
            hold = c.intro_hold_portion * self.intro_s
            pan = c.intro_pan_deg if c.intro_pan else 0.0
            if t < hold:
                deg = self.focus_deg + pan * ease_in_out(t / hold if hold > 0 else 1.0)
                (cx, cy), zoom = self._rim_point(deg), c.intro_zoom
            else:
                v = ease_in_out((t - hold) / max(self.intro_s - hold, 1e-9))
                px, py = self._rim_point(self.focus_deg + pan)
                zoom = c.intro_zoom ** (1.0 - v)
                cx, cy = px + v * (fx - px), py + v * (fy - py)
        elif c.outro_push_in > 1 and t >= self.draw_end_s and self.duration_s > self.draw_end_s:
            u = ease_in_out((t - self.draw_end_s) / (self.duration_s - self.draw_end_s))
            zoom = 1.0 + (c.outro_push_in - 1.0) * u
            bx, by = self.board_center
            cx, cy = fx + u * (bx - fx), fy + u * (by - fy)
        zoom *= self.overscan
        dx, dy, rot = self._handheld(t)
        cx, cy = self._clamp(cx + dx, cy + dy, zoom, rot)
        return View(cx, cy, zoom, rot)

    # ------------------------------------------------------------ warp

    def set_hires_source(self, frame: np.ndarray, scale: float) -> None:
        """Static scene rendered at `scale` x resolution, used while the intro is zoomed in."""
        self._hires, self._hires_scale = frame, float(scale)

    @staticmethod
    def matrix(view: View, frame_center: tuple[float, float], source_scale: float = 1.0) -> np.ndarray:
        """2x3 affine source -> output: out = zoom * R(rot) * (src / s - C) + F."""
        a = math.radians(view.rot_deg)
        # screen y points down: a counter-clockwise rotation on screen uses (cos, sin; -sin, cos)
        rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        lin = view.zoom / source_scale * rot
        off = np.array(frame_center) - view.zoom * rot @ np.array([view.cx, view.cy])
        return np.hstack([lin, off[:, None]])

    def homography(self, t: float, pre: np.ndarray) -> np.ndarray:
        """3x3 plane canvas -> output at time t for a tilted view with table homography `pre`."""
        m = self.matrix(self.view(t), self.frame_center)
        return np.vstack([m, [0.0, 0.0, 1.0]]) @ pre

    def apply(
        self, frame: np.ndarray, t: float, out: np.ndarray | None = None, pre: np.ndarray | None = None
    ) -> np.ndarray:
        """Warp `frame` (RGBA, 1x) for time t; uses the hi-res source while zoomed in during the intro.
        `pre` (tilted views): 3x3 homography `frame` (plane canvas) -> 1x screen, applied first; the
        hi-res source is then already in screen space."""
        v = self.view(t)
        use_hires = self._hires is not None and t < self.intro_s and v.zoom >= HIRES_MIN_ZOOM
        if pre is not None and not use_hires:
            m3 = np.vstack([self.matrix(v, self.frame_center), [0.0, 0.0, 1.0]]) @ pre
            return cv2.warpPerspective(
                frame, m3, (self.w, self.h), dst=out, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        if v == View(*self.frame_center, 1.0, 0.0):
            if out is None:
                return frame
            out[...] = frame
            return out
        src, scale = frame, 1.0
        if use_hires:
            src, scale = self._hires, self._hires_scale
        m = self.matrix(v, self.frame_center, scale)
        res = cv2.warpAffine(
            src, m, (self.w, self.h), dst=out, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        return res
