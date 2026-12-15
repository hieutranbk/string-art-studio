"""Cinematic hand mode (experimental, task 5.11, docs/04 §5.9).

The sprite hand is replaced, on a range of frames (by default the intro close-up), by frames rendered
one by one in Blender with the MPFB rig:

1. `export_track` replays the render's hand animation (`build_render`, the same `HandAnimator` calls as
   `render_video`) and writes `track.json`: per frame the fingertip, the direction and distance to the
   shoulder, the pose (and the pose being faded out), the sprite scale, the camera zoom, the visible
   part of the layout and the scene light.
2. `scripts/hands/blender_cinematic.py` (Blender) poses the arm per frame: the finger poses are blended
   in 3D, the elbow bend is solved so that the shoulder lies at the requested distance (the same rig
   and forearm as the sprites), the camera turns with the hand and the sun follows the scene light.
   Only the visible part is rendered, at one render pixel per output pixel. It writes
   `f<frame>.beauty/.nails/.nailtip.png` and `frames.json`.
3. `render_video(..., hand_frames=dir)` (`stringart render --hand-frames dir`) draws those frames
   instead of the main hand's sprites: nail polish as for the sprites, the same drop shadow, the threads
   still follow the animated fingertip. Frames outside the range use the sprites.

Only top-down scenes are supported (no tilted view).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from stringart.generator.darkness import srgb_to_linear

if TYPE_CHECKING:
    from stringart.config import SceneConfig
    from stringart.render.hand import ShadowSpec

TRACK_VERSION = 1
TRACK_FILE = "track.json"
FRAMES_FILE = "frames.json"
# raw Blender render scale of the sprite set (scripts/hands/blender_hand.py PX_PER_UNIT): the packer
# only crops, so one sprite-set pixel is 1/3600 Blender unit; the Blender script checks it
SPRITE_PX_PER_UNIT = 3600.0
# the towards-light direction (image axes: x right, y down, z to the viewer) of the sprite renders,
# used when the scene has no shadow direction or the set is not relightable
DEFAULT_LIGHT = (-0.45, -0.55, 1.0)


class CinematicError(ValueError):
    """Invalid cinematic track / frames."""


# ----------------------------------------------------------------------------- export


def _towards_light(scene: SceneConfig, sprites: object) -> tuple[float, float, float]:
    from stringart.render.hand import scene_light

    light = scene_light(scene.hands, sprites)  # type: ignore[arg-type]
    v = np.asarray(light if light is not None else DEFAULT_LIGHT, float)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    return (float(v[0]), float(v[1]), float(v[2]))


def export_track(
    sequence_file: Path,
    scene: SceneConfig,
    out_dir: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    detail: float = 1.0,
) -> Path:
    """Write `out_dir/track.json` for the frames with start_s <= t < end_s (default: the intro).

    `detail` multiplies the render resolution (1 = one render pixel per output pixel)."""
    from stringart.render import build_render
    from stringart.render.hand import SHADOW_BASE, SHADOW_BLUR_LIFT

    if scene.view.tilt_deg > 0:
        raise CinematicError("the cinematic hand supports top-down scenes only (view.tilt_deg = 0)")
    rs = build_render(Path(sequence_file), scene)
    hands, tl, camera = rs.hands, rs.timeline, rs.camera
    if hands is not None and not hasattr(hands, "samples"):  # PartHands
        raise CinematicError("cinematic hand frames are not supported for multicolor (schema v2) files")
    if hands is None:
        raise CinematicError("the scene has no hand (hands.enabled is false or nothing to string)")
    if end_s is None:
        end_s = tl.intro_s
    if end_s <= start_s:
        raise CinematicError(f"empty time range [{start_s}, {end_s}) (intro is {tl.intro_s:g} s)")
    rig = hands.rig
    w, h, fps = scene.output.width, scene.output.height, scene.output.fps
    light = _towards_light(scene, rig.sprites)
    sh = scene.hands.shadow
    pad_out = math.hypot(*sh.offset) * (SHADOW_BASE + 1.0) + 3 * sh.blur_px * (1 + SHADOW_BLUR_LIFT) + 4
    style = scene.hands.style
    frames = []
    for f in range(tl.n_frames):
        t = tl.frame_time(f)
        if t >= end_s:
            break
        samples = hands.samples(t, 1.0 / fps)  # exactly the calls of draw_hand_layers
        if t < start_s:
            continue
        st, pl = samples[-1]
        m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        zoom = 1.0
        if camera.enabled:
            v = camera.view(t)
            m, zoom = camera.matrix(v, camera.frame_center), float(v.zoom)
        inv = cv2.invertAffineTransform(m)
        corners = np.array([[-pad_out, -pad_out], [w + pad_out, -pad_out], [w + pad_out, h + pad_out]])
        corners = np.vstack([corners, [[-pad_out, h + pad_out]]])
        vis = corners @ inv[:, :2].T + inv[:, 2]
        tip = np.asarray(pl.fingertip, float)
        sx, sy = rig.shoulder(pl.side, pl.fingertip, pl.scale)
        mirror = pl.side != "right"  # the rig is a right arm; a left hand is rendered mirrored
        heading = pl.heading_deg + st.angle_noise_deg
        rel = vis - tip
        lx, ly, lz = light
        if mirror:
            heading, rel, lx = 180.0 - heading, rel * (-1.0, 1.0), -lx
        frames.append(
            {
                "frame": f,
                "t": round(t, 6),
                "visible": bool(st.visible),
                "side": pl.side,
                "mirror": mirror,
                "pose": st.pose,
                "prev_pose": st.prev_pose,
                "blend": round(float(st.blend), 5),
                "tip": [round(float(tip[0]), 4), round(float(tip[1]), 4)],
                "heading_deg": round(float(heading), 5),
                "reach_px": round(float(math.hypot(sx - tip[0], sy - tip[1])), 4),
                "px_per_unit": round(SPRITE_PX_PER_UNIT * rig.base_scale * pl.scale, 5),
                "zoom": round(zoom * detail, 6),
                "view_rel": [[round(float(x), 3), round(float(y), 3)] for x, y in rel],
                "light": [round(lx, 6), round(ly, 6), round(lz, 6)],
            }
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "version": TRACK_VERSION,
        "sprite_px_per_unit": SPRITE_PX_PER_UNIT,
        "width": w,
        "height": h,
        "fps": fps,
        "style": {"bracelet": style.bracelet, "ring": style.ring},
        "frames": frames,
    }
    path = out_dir / TRACK_FILE
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- frames


def pack_nails(nails: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Raw nail renders -> the packed nail layer of the sprites (uint8 RGBA): R = polish shading
    (luminance of the white-gloss render), G = French-tip mask, B = finger id x 51, A = coverage."""
    cov = nails[..., 3]
    shade = (nails[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)).clip(0, 255)
    fid_lin = srgb_to_linear(tip[..., 1].astype(np.float32) / 255.0)
    fid = np.clip(np.rint(fid_lin / 0.2), 0, 5).astype(np.uint8)
    packed = np.dstack([shade.astype(np.uint8), tip[..., 0], (fid * 51).astype(np.uint8), cov])
    packed[cov == 0] = 0
    return packed


def _read_rgba(path: Path) -> np.ndarray:
    if not path.is_file():
        raise CinematicError(f"missing hand frame image: {path}")
    return np.asarray(Image.open(path).convert("RGBA"))


@dataclass(frozen=True)
class _FrameMeta:
    tip: tuple[float, float]
    mirror: bool
    empty: bool
    pinch: tuple[float, float] = (0.0, 0.0)  # render px
    zoom: float = 1.0  # render px per layout px


class CinematicFrames:
    """Blender-rendered hand frames of a track directory (premultiplied images + placement)."""

    def __init__(self, directory: Path, frames: dict[int, _FrameMeta], scene: SceneConfig) -> None:
        self.directory = directory
        self.frames = frames
        self.style = scene.hands.style

    @classmethod
    def load(cls, directory: Path, scene: SceneConfig, n_frames: int | None = None) -> CinematicFrames:
        """Read track.json + frames.json; the track must match the scene's size, fps and accessories."""
        directory = Path(directory)
        for name in (TRACK_FILE, FRAMES_FILE):
            if not (directory / name).is_file():
                raise CinematicError(f"{directory / name} not found (export the track, then run Blender)")
        track = json.loads((directory / TRACK_FILE).read_text(encoding="utf-8"))
        done = json.loads((directory / FRAMES_FILE).read_text(encoding="utf-8"))
        if track.get("version") != TRACK_VERSION:
            raise CinematicError(f"unsupported track version {track.get('version')}")
        o = scene.output
        if (track["width"], track["height"]) != (o.width, o.height) or abs(track["fps"] - o.fps) > 1e-6:
            raise CinematicError(
                f"hand frames are for {track['width']}x{track['height']} @ {track['fps']} fps, "
                f"the scene renders {o.width}x{o.height} @ {o.fps} fps (export the track again)"
            )
        st = scene.hands.style
        if track["style"] != {"bracelet": st.bracelet, "ring": st.ring}:
            raise CinematicError(
                f"hand frames were rendered with accessories {track['style']}, the scene has "
                f"bracelet {st.bracelet!r}, ring {st.ring} (export and render again)"
            )
        rendered = done.get("frames", {})
        frames: dict[int, _FrameMeta] = {}
        for fr in track["frames"]:
            f = int(fr["frame"])
            r = rendered.get(str(f))
            if r is None:
                continue  # not rendered (yet): the sprites are drawn
            if n_frames is not None and f >= n_frames:
                raise CinematicError(f"hand frame {f} is past the video's {n_frames} frames")
            tip = (float(fr["tip"][0]), float(fr["tip"][1]))
            if r.get("empty"):
                frames[f] = _FrameMeta(tip, bool(fr["mirror"]), True)
            else:
                frames[f] = _FrameMeta(
                    tip,
                    bool(fr["mirror"]),
                    False,
                    (float(r["pinch"][0]), float(r["pinch"][1])),
                    float(r["zoom"]),
                )
        return cls(directory, frames, scene)

    def __contains__(self, f: int) -> bool:
        return f in self.frames

    def image(self, f: int) -> tuple[np.ndarray | None, np.ndarray | None] | None:
        """(premultiplied uint8 RGBA, 2x3 image px -> layout px) of frame f; (None, None) when the
        hand is out of view on that frame; None when f is not covered (draw the sprites)."""
        from stringart.render.hand import apply_nails

        meta = self.frames.get(f)
        if meta is None:
            return None
        if meta.empty:
            return None, None
        stem = self.directory / f"f{f:05d}"
        img = _read_rgba(stem.with_suffix(".beauty.png")).copy()
        nails = pack_nails(
            _read_rgba(stem.with_suffix(".nails.png")), _read_rgba(stem.with_suffix(".nailtip.png"))
        )
        apply_nails(img, nails, (0, 0), self.style)
        a = img[..., 3:4].astype(np.uint16)
        pre = img.copy()
        pre[..., :3] = ((img[..., :3].astype(np.uint16) * a + 127) // 255).astype(np.uint8)
        px, py = meta.pinch
        if meta.mirror:
            pre = np.ascontiguousarray(pre[:, ::-1])
            px = pre.shape[1] - 1 - px
        k = 1.0 / meta.zoom
        m = np.array([[k, 0.0, meta.tip[0] - k * px], [0.0, k, meta.tip[1] - k * py]])
        return pre, m


def draw_image(
    frame: np.ndarray,
    image: np.ndarray,
    m: np.ndarray,
    opacity: float = 1.0,
    shadow: ShadowSpec | None = None,
) -> None:
    """Draw a premultiplied RGBA image warped by `m` (2x3, image -> frame px) over `frame` (opaque
    uint8 RGBA, in place), with the hand's soft drop shadow under it."""
    from stringart.render.hand import HandRig, _over_into, _shadow_into

    if opacity <= 0:
        return
    fh, fw = frame.shape[:2]
    h, w = image.shape[:2]
    pts = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float) @ m[:, :2].T + m[:, 2]
    x0, y0 = (int(v) - 1 for v in np.floor(pts.min(axis=0)))
    x1, y1 = (int(v) + 2 for v in np.ceil(pts.max(axis=0)))
    if shadow is not None:
        pad = int(np.ceil(np.hypot(*shadow.offset) + 3 * shadow.sigma)) + 2
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x0 >= x1 or y0 >= y1:
        return
    mm = m.copy()
    mm[:, 2] -= (x0, y0)
    acc = cv2.warpAffine(
        image, mm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    roi = frame[y0:y1, x0:x1]
    if shadow is not None and shadow.opacity > 0:
        # shadow.opacity already carries the hand's opacity (shadow_for)
        _shadow_into(roi, HandRig._shadow_mask(acc[..., 3], shadow), float(min(shadow.opacity, 1.0)))
    _over_into(roi, acc, float(min(opacity, 1.0)))
