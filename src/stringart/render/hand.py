"""Craftsman hand sprites: loading, appearance (nails, bracelet, ring), mirroring. Spec: docs/04 §5.

Roadmap task 3.1 (sprites, styles) and 3.2 (`HandRig`: shoulder anchor, rotation about the
fingertip with a turn-rate limit, dominant/switching hand, reach and lift scale). Motion: tasks 3.3+.

A sprite set lives in `<sprites_dir>/<model>/` and is produced by `scripts/hands/` (Blender + MPFB2,
CC0). `hands.json` lists the poses; every anchor is in sprite pixels (x right, y down) of the
pose's main image. The upper arm leaves the sprite through its bottom edge (`arm_exit`), so the arm
is lengthened by repeating the last row (cv2 BORDER_REPLICATE) so it always reaches the frame edge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from numba import njit, prange
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from stringart.config import HandsConfig, HandStyleConfig
from stringart.generator.darkness import hex_to_linear_rgb, linear_to_srgb, srgb_to_linear
from stringart.render.scene import SceneGeometry

REQUIRED_POSES = ("pinch", "pinch_reach", "wrap_a", "wrap_b", "tug", "rest")

# polish colours (sRGB hex); "pastel" is per finger, thumb .. little finger
NAIL_COLORS: dict[str, tuple[str, ...]] = {
    "nude_pink": ("#d9a19a",),
    "classic_red": ("#a8102a",),
    "glitter": ("#c98bb0",),
    "pastel": ("#f4a9bd", "#a9d8ec", "#bfe3b0", "#f6dc93", "#cdb8ee"),
}
FRENCH_BASE = "#f0c9c2"  # sheer pink, 55% opacity over the natural nail
FRENCH_BASE_OPACITY = 0.55
FRENCH_TIP = "#fbf9f4"
POLISH_SPECULAR = 1.6  # gain on the highlight above the diffuse reference
GLITTER_DENSITY = 0.08
GLITTER_GAIN = 0.55


class HandAssetError(ValueError):
    """A hand sprite set is missing or inconsistent."""


class _Meta(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Layer(_Meta):
    file: str
    offset: tuple[int, int]


class _PoseMeta(_Meta):
    file: str
    size: tuple[int, int]
    fingertip: tuple[float, float]
    thread_exit: tuple[float, float]
    wrist: tuple[float, float]
    arm_exit: tuple[float, float]
    arm_exit_width: int = Field(gt=0)
    arm_direction_deg: float
    hand_width_px: float = Field(gt=0)
    nails: _Layer | None = None
    accessories: dict[str, _Layer] = Field(default_factory=dict)


class _SetMeta(_Meta):
    name: str
    hand: str
    source: str
    license: str
    light_from: str
    accessories: list[str]
    poses: dict[str, _PoseMeta]


@dataclass
class HandPose:
    """One pose of a right (or mirrored left) hand. Images are uint8 RGBA, straight alpha, sRGB."""

    name: str
    image: np.ndarray
    fingertip: tuple[float, float]
    thread_exit: tuple[float, float]
    wrist: tuple[float, float]
    arm_exit: tuple[float, float]
    arm_exit_width: int
    arm_direction_deg: float
    hand_width_px: float
    nails: np.ndarray | None = None  # R shade, G French tip, B finger id * 51, A coverage
    nails_offset: tuple[int, int] = (0, 0)
    accessories: dict[str, tuple[np.ndarray, tuple[int, int]]] = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        return self.image.shape[1], self.image.shape[0]

    def mirrored(self) -> HandPose:
        """Left hand: flip horizontally (x -> w - 1 - x)."""
        w = self.image.shape[1]

        def fx(p: tuple[float, float]) -> tuple[float, float]:
            return (w - 1 - p[0], p[1])

        def flip_layer(arr: np.ndarray, off: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
            return arr[:, ::-1].copy(), (w - off[0] - arr.shape[1], off[1])

        nails, noff = (None, (0, 0)) if self.nails is None else flip_layer(self.nails, self.nails_offset)
        return HandPose(
            name=self.name,
            image=self.image[:, ::-1].copy(),
            fingertip=fx(self.fingertip),
            thread_exit=fx(self.thread_exit),
            wrist=fx(self.wrist),
            arm_exit=fx(self.arm_exit),
            arm_exit_width=self.arm_exit_width,
            arm_direction_deg=(180.0 - self.arm_direction_deg + 180.0) % 360.0 - 180.0,
            hand_width_px=self.hand_width_px,
            nails=nails,
            nails_offset=noff,
            accessories={k: flip_layer(a, o) for k, (a, o) in self.accessories.items()},
        )


def _read_png(path: Path) -> np.ndarray:
    try:
        return np.asarray(Image.open(path).convert("RGBA"))
    except (OSError, ValueError) as e:
        raise HandAssetError(f"cannot read {path}: {e}") from e


def _inside(p: tuple[float, float], w: int, h: int) -> bool:
    return 0 <= p[0] <= w - 1 and 0 <= p[1] <= h - 1


class HandSpriteSet:
    """All poses of one hand model (right hand as rendered; `left()` mirrors)."""

    def __init__(self, name: str, poses: dict[str, HandPose], accessories: list[str], license: str) -> None:
        self.name = name
        self.poses = poses
        self.accessories = accessories
        self.license = license

    @classmethod
    def load(cls, directory: Path) -> HandSpriteSet:
        """Load and validate `<directory>/hands.json` and its images."""
        directory = Path(directory)
        meta_path = directory / "hands.json"
        if not meta_path.is_file():
            raise HandAssetError(f"hand sprite set not found: {meta_path} (see scripts/hands/)")
        try:
            meta = _SetMeta.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
        except (ValidationError, json.JSONDecodeError) as e:
            raise HandAssetError(f"{meta_path}: invalid hands.json: {e}") from e
        missing = [p for p in REQUIRED_POSES if p not in meta.poses]
        if missing:
            raise HandAssetError(f"{meta_path}: missing poses {missing}")
        poses = {}
        for name, pm in meta.poses.items():
            img = _read_png(directory / pm.file)
            h, w = img.shape[:2]
            if (w, h) != tuple(pm.size):
                raise HandAssetError(f"{name}: image is {w}x{h}, hands.json says {pm.size}")
            for key in ("fingertip", "thread_exit", "wrist", "arm_exit"):
                if not _inside(getattr(pm, key), w, h):
                    raise HandAssetError(f"{name}: {key} {getattr(pm, key)} outside the {w}x{h} sprite")
            if img[-1, :, 3].max() < 128:
                raise HandAssetError(f"{name}: the arm must leave the sprite through the bottom edge")
            nails, noff = None, (0, 0)
            if pm.nails is not None:
                nails, noff = _read_png(directory / pm.nails.file), tuple(pm.nails.offset)
            accs = {}
            for acc, layer in pm.accessories.items():
                accs[acc] = (_read_png(directory / layer.file), tuple(layer.offset))
            poses[name] = HandPose(
                name=name,
                image=img,
                fingertip=tuple(pm.fingertip),
                thread_exit=tuple(pm.thread_exit),
                wrist=tuple(pm.wrist),
                arm_exit=tuple(pm.arm_exit),
                arm_exit_width=pm.arm_exit_width,
                arm_direction_deg=pm.arm_direction_deg,
                hand_width_px=pm.hand_width_px,
                nails=nails,
                nails_offset=noff,
                accessories=accs,
            )
        return cls(meta.name, poses, list(meta.accessories), meta.license)

    def left(self) -> HandSpriteSet:
        """The same set mirrored into a left hand."""
        return HandSpriteSet(
            self.name, {k: p.mirrored() for k, p in self.poses.items()}, self.accessories, self.license
        )

    def styled(self, style: HandStyleConfig) -> dict[str, np.ndarray]:
        """Pose name -> premultiplied uint8 RGBA sprite with nails/bracelet/ring applied."""
        for acc in [style.bracelet] if style.bracelet != "none" else []:
            if acc not in self.accessories:
                raise HandAssetError(f"bracelet {acc!r} not in sprite set {self.name} ({self.accessories})")
        if style.ring and "ring" not in self.accessories:
            raise HandAssetError(f"sprite set {self.name} has no ring layer")
        return {name: style_pose(pose, style) for name, pose in self.poses.items()}


def _polish_rgb(style: HandStyleConfig, finger: np.ndarray) -> np.ndarray:
    """Linear polish colour per nail pixel (N, 3)."""
    if style.nails == "custom":
        colors: tuple[str, ...] = (style.nail_color or "#000000",)
    else:
        colors = NAIL_COLORS[style.nails]
    table = np.array([hex_to_linear_rgb(c) for c in colors], dtype=np.float32)
    idx = np.clip(finger.astype(np.int64) - 1, 0, 4) % len(table)
    return table[idx]


def apply_nails(
    image: np.ndarray, nails: np.ndarray, offset: tuple[int, int], style: HandStyleConfig
) -> None:
    """Paint nail polish onto `image` (straight uint8 RGBA, in place)."""
    if style.nails == "natural":
        return
    ox, oy = offset
    h, w = nails.shape[:2]
    region = image[oy : oy + h, ox : ox + w]
    cov = nails[..., 3].astype(np.float32) / 255.0
    sel = cov > 0
    if not sel.any():
        return
    shade = srgb_to_linear(nails[..., 0][sel].astype(np.float32) / 255.0)
    tip = nails[..., 1][sel].astype(np.float32) / 255.0
    finger = np.rint(nails[..., 2][sel] / 51.0)
    base = srgb_to_linear(region[..., :3][sel].astype(np.float32) / 255.0)
    ref = max(float(np.percentile(shade, 85)), 1e-3)
    diffuse = np.minimum(shade / ref, 1.0)[:, None]
    spec = (np.maximum(shade - ref, 0.0) * POLISH_SPECULAR)[:, None]
    a = cov[sel][:, None]
    if style.nails == "french":
        polish = np.array(hex_to_linear_rgb(FRENCH_BASE), dtype=np.float32)[None, :]
        tip_rgb = np.array(hex_to_linear_rgb(FRENCH_TIP), dtype=np.float32)[None, :]
        color = polish * (1 - tip[:, None]) + tip_rgb * tip[:, None]
        a = a * (FRENCH_BASE_OPACITY + (1 - FRENCH_BASE_OPACITY) * tip[:, None])
    else:
        color = _polish_rgb(style, finger)
    lit = color * diffuse + spec
    if style.nails == "glitter":
        rng = np.random.default_rng(style.seed)
        sparkle = (rng.random(lit.shape[0]) < GLITTER_DENSITY).astype(np.float32)
        lit = lit + (sparkle * GLITTER_GAIN * rng.random(lit.shape[0]))[:, None]
    out = base * (1 - a) + np.clip(lit, 0, 1) * a
    region[..., :3][sel] = np.clip(np.rint(linear_to_srgb(out) * 255.0), 0, 255).astype(np.uint8)


def _over_premul(dst: np.ndarray, src: np.ndarray, offset: tuple[int, int]) -> None:
    """dst (float premultiplied RGBA, 0..1) <- src (straight uint8 RGBA) over dst at offset."""
    ox, oy = offset
    h, w = src.shape[:2]
    s = src.astype(np.float32) / 255.0
    sa = s[..., 3:4]
    region = dst[oy : oy + h, ox : ox + w]
    region[..., :3] = s[..., :3] * sa + region[..., :3] * (1 - sa)
    region[..., 3:4] = sa + region[..., 3:4] * (1 - sa)


def to_premultiplied(image: np.ndarray) -> np.ndarray:
    """Straight uint8 RGBA -> premultiplied float32 RGBA in 0..1."""
    f = image.astype(np.float32) / 255.0
    f[..., :3] *= f[..., 3:4]
    return f


def style_pose(pose: HandPose, style: HandStyleConfig) -> np.ndarray:
    """Premultiplied uint8 RGBA sprite of `pose` with the given nails/bracelet/ring."""
    img = pose.image.copy()
    if pose.nails is not None:
        apply_nails(img, pose.nails, pose.nails_offset, style)
    out = to_premultiplied(img)
    layers = ([style.bracelet] if style.bracelet != "none" else []) + (["ring"] if style.ring else [])
    for acc in layers:
        if acc in pose.accessories:
            arr, off = pose.accessories[acc]
            _over_premul(out, arr, off)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


@lru_cache(maxsize=4)
def load_hand_set(directory: Path) -> HandSpriteSet:
    """Cached `HandSpriteSet.load`."""
    return HandSpriteSet.load(Path(directory))


# ============================================================================ placement (task 3.2)

REF_POSE = "rest"  # hand width reference: every pose is scaled by the same factor
REACH_SCALE = (0.95, 1.05)  # near / far from the shoulder (docs/04 §5.3)
LIFT_SCALE = 0.04  # +4% * h
REACH_POSE_ON = 0.70  # normalized reach above which the carry pose becomes pinch_reach ...
REACH_POSE_OFF = 0.60  # ... and below which it returns to pinch (hysteresis)
ANGLE_SMOOTH_S = 0.05  # first-order smoothing of the arm angle before the rate limit


def wrap_deg(a: float) -> float:
    """Angle in degrees wrapped to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


class AngleFilter:
    """Smooths an angle and limits its rate; always turns the short way round (never flips)."""

    def __init__(self, max_rate_deg_s: float, smooth_s: float = ANGLE_SMOOTH_S) -> None:
        self.max_rate = float(max_rate_deg_s)
        self.smooth_s = float(smooth_s)
        self.value: float | None = None
        self.t: float | None = None

    def reset(self) -> None:
        """Forget the state: the next update snaps to its target."""
        self.value = self.t = None

    def update(self, target_deg: float, t: float) -> float:
        """Advance to time t (seconds) towards `target_deg`; returns the filtered angle."""
        if self.value is None or self.t is None:
            self.value, self.t = wrap_deg(target_deg), t
            return self.value
        dt = max(t - self.t, 0.0)
        self.t = t
        diff = wrap_deg(target_deg - self.value)
        step = diff * (1.0 - np.exp(-dt / self.smooth_s)) if self.smooth_s > 0 else diff
        lim = self.max_rate * dt
        self.value = wrap_deg(self.value + float(np.clip(step, -lim, lim)))
        return self.value


class HandSelector:
    """Which hand threads: the dominant one, or (switch_hands) the one on the target's board half."""

    def __init__(self, cfg: HandsConfig, geometry: SceneGeometry) -> None:
        self.side: str = cfg.handedness
        self.switch = cfg.switch_hands
        self.cx = geometry.center[0]
        self.margin = geometry.pin_circle_radius * float(np.sin(np.radians(cfg.switch_hysteresis_deg)))

    def update(self, target_xy: tuple[float, float], allow_switch: bool = True) -> str:
        """Hand for a target point; changes only when allowed and past the hysteresis band."""
        if self.switch and allow_switch:
            dx = target_xy[0] - self.cx
            if self.side == "right" and dx < -self.margin:
                self.side = "left"
            elif self.side == "left" and dx > self.margin:
                self.side = "right"
        return self.side


@dataclass(frozen=True)
class PreparedSprite:
    """A styled pose pre-scaled to frame size (premultiplied uint8 RGBA) with scaled anchors."""

    image: np.ndarray
    fingertip: tuple[float, float]
    thread_exit: tuple[float, float]
    wrist: tuple[float, float]
    arm_exit: tuple[float, float]
    arm_direction_deg: float
    scale: float  # frame px per prepared px at zoom 1 (1 / detail)


@dataclass(frozen=True)
class HandPlacement:
    """Where and how a hand sprite is drawn in one frame."""

    side: str
    pose: str
    fingertip: tuple[float, float]  # frame px
    angle_deg: float  # rotation applied to the sprite (image coordinates, y down)
    scale: float  # extra scale on top of the base size (reach x lift)
    matrix: np.ndarray  # 2x3 affine: prepared sprite px -> frame px
    thread_exit: tuple[float, float]  # frame px


def placement_matrix(
    src: tuple[float, float], dst: tuple[float, float], angle_deg: float, scale: float
) -> np.ndarray:
    """2x3 affine p -> dst + scale * R(angle) (p - src); R adds `angle` to atan2 angles (y down)."""
    a = np.radians(angle_deg)
    c, s = np.cos(a) * scale, np.sin(a) * scale
    lin = np.array([[c, -s], [s, c]])
    off = np.asarray(dst, float) - lin @ np.asarray(src, float)
    return np.hstack([lin, off[:, None]])


def apply_affine(m: np.ndarray, p: tuple[float, float]) -> tuple[float, float]:
    """Apply a 2x3 affine to one point."""
    return (
        float(m[0, 0] * p[0] + m[0, 1] * p[1] + m[0, 2]),
        float(m[1, 0] * p[0] + m[1, 1] * p[1] + m[1, 2]),
    )


@njit(cache=True, parallel=True)
def _over_into(dst: np.ndarray, src: np.ndarray, opacity: float) -> None:
    """dst (opaque uint8 RGBA) <- premultiplied src * opacity over dst, in place."""
    h, w = dst.shape[0], dst.shape[1]
    for y in prange(h):
        for x in range(w):
            a = src[y, x, 3] * opacity / 255.0
            if a <= 0.0:
                continue
            for c in range(3):
                v = src[y, x, c] * opacity + dst[y, x, c] * (1.0 - a)
                if v > 255.0:
                    v = 255.0
                dst[y, x, c] = np.uint8(v + 0.5)


class HandRig:
    """Places the craftsman hand: shoulder anchor, rotation about the fingertip, size (docs/04 §5.3)."""

    def __init__(
        self,
        cfg: HandsConfig,
        geometry: SceneGeometry,
        frame_size: tuple[int, int],
        sprites: HandSpriteSet | None = None,
        detail: float = 1.0,
    ) -> None:
        self.cfg = cfg
        self.geometry = geometry
        self.w, self.h = frame_size
        self.detail = float(detail)
        self.sprites = sprites if sprites is not None else load_hand_set(cfg.sprites_dir / cfg.model)
        sides = {"left", "right"} if cfg.switch_hands else {cfg.handedness}
        missing = sorted(s for s in sides if s not in cfg.shoulder_anchors)
        if missing:
            raise ValueError(f"hands.shoulder_anchors needs an anchor for the {', '.join(missing)} hand")
        board_d = 2.0 * geometry.outer_radius
        self.base_scale = cfg.scale * board_d / self.sprites.poses[REF_POSE].hand_width_px
        self.selector = HandSelector(cfg, geometry)
        self._filters = {s: AngleFilter(cfg.max_turn_deg_s) for s in ("left", "right")}
        self._reaching = {"left": False, "right": False}
        self._sets: dict[str, HandSpriteSet] = {"right": self.sprites}
        self._styled: dict[str, dict[str, np.ndarray]] = {}
        self._prepared: dict[tuple[str, str], PreparedSprite] = {}
        pins = np.asarray(geometry.pins_xy, float)
        self._reach_range: dict[str, tuple[float, float]] = {}
        for side, (sx, sy) in cfg.shoulder_anchors.items():
            d = np.hypot(pins[:, 0] - sx, pins[:, 1] - sy)
            self._reach_range[side] = (float(d.min()), float(d.max()))

    # ------------------------------------------------------------ sprites

    def sprite(self, side: str, pose: str) -> PreparedSprite:
        """Styled pose for a hand, pre-scaled to the frame (x detail), cached."""
        key = (side, pose)
        if key not in self._prepared:
            if side not in self._sets:
                self._sets[side] = self.sprites.left() if side == "left" else self.sprites
            if side not in self._styled:
                self._styled[side] = self._sets[side].styled(self.cfg.style)
            src = self._styled[side][pose]
            meta = self._sets[side].poses[pose]
            k = self.base_scale * self.detail
            nw, nh = max(1, int(round(src.shape[1] * k))), max(1, int(round(src.shape[0] * k)))
            interp = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
            img = cv2.resize(src, (nw, nh), interpolation=interp)
            kx, ky = nw / src.shape[1], nh / src.shape[0]

            def sc(p: tuple[float, float]) -> tuple[float, float]:
                return ((p[0] + 0.5) * kx - 0.5, (p[1] + 0.5) * ky - 0.5)

            tip, ex = sc(meta.fingertip), (sc(meta.arm_exit)[0], nh - 1.0)
            img.setflags(write=False)
            self._prepared[key] = PreparedSprite(
                image=img,
                fingertip=tip,
                thread_exit=sc(meta.thread_exit),
                wrist=sc(meta.wrist),
                arm_exit=ex,
                arm_direction_deg=float(np.degrees(np.arctan2(ex[1] - tip[1], ex[0] - tip[0]))),
                scale=1.0 / self.detail,
            )
        return self._prepared[key]

    # ------------------------------------------------------------ placement

    def reach(self, side: str, xy: tuple[float, float]) -> float:
        """0 at the pin nearest the shoulder, 1 at the farthest pin."""
        sx, sy = self.cfg.shoulder_anchors[side]
        lo, hi = self._reach_range[side]
        return float(np.clip((np.hypot(xy[0] - sx, xy[1] - sy) - lo) / max(hi - lo, 1e-9), 0.0, 1.0))

    def carry_pose(self, side: str, xy: tuple[float, float]) -> str:
        """pinch or pinch_reach for a carry towards xy, with hysteresis."""
        r = self.reach(side, xy)
        if r > REACH_POSE_ON:
            self._reaching[side] = True
        elif r < REACH_POSE_OFF:
            self._reaching[side] = False
        return "pinch_reach" if self._reaching[side] else "pinch"

    def place(
        self,
        xy: tuple[float, float],
        t: float,
        pose: str = "pinch",
        height: float = 0.0,
        side: str | None = None,
    ) -> HandPlacement:
        """Placement with the fingertip exactly at xy (frame px) at time t; call once per frame, in order."""
        side = side or self.selector.side
        spr = self.sprite(side, pose)
        sx, sy = self.cfg.shoulder_anchors[side]
        target = float(np.degrees(np.arctan2(sy - xy[1], sx - xy[0]))) - spr.arm_direction_deg
        angle = self._filters[side].update(target, t)
        lift = 1.0 + LIFT_SCALE * float(np.clip(height, 0.0, 1.0))
        s = (REACH_SCALE[0] + (REACH_SCALE[1] - REACH_SCALE[0]) * self.reach(side, xy)) * lift
        m = placement_matrix(spr.fingertip, xy, angle, s * spr.scale)
        return HandPlacement(
            side, pose, (float(xy[0]), float(xy[1])), angle, s, m, apply_affine(m, spr.thread_exit)
        )

    def reset(self) -> None:
        """Forget angle/pose state (e.g. after a cut)."""
        for f in self._filters.values():
            f.reset()
        self._reaching = {"left": False, "right": False}

    # ------------------------------------------------------------ drawing

    def _roi(self, m: np.ndarray, spr: PreparedSprite) -> tuple[int, int, int, int] | None:
        h, w = spr.image.shape[:2]
        corners = [apply_affine(m, p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
        down = np.array([m[0, 1], m[1, 1]])
        down = down / max(float(np.hypot(*down)), 1e-12) * float(np.hypot(self.w, self.h))
        pts = np.array(corners + [(c[0] + down[0], c[1] + down[1]) for c in corners[2:]])
        x0, y0 = (int(v) - 1 for v in np.floor(pts.min(axis=0)))
        x1, y1 = (int(v) + 2 for v in np.ceil(pts.max(axis=0)))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        return None if x0 >= x1 or y0 >= y1 else (x0, y0, x1, y1)

    def render(self, frame: np.ndarray, placement: HandPlacement, opacity: float = 1.0) -> None:
        """Draw the hand over `frame` (opaque uint8 RGBA, in place).

        The arm is extended past the sprite's bottom edge by repeating its last row, so it always
        reaches the frame border."""
        spr = self.sprite(placement.side, placement.pose)
        roi = self._roi(placement.matrix, spr)
        if roi is None or opacity <= 0:
            return
        x0, y0, x1, y1 = roi
        m = placement.matrix.copy()
        m[:, 2] -= (x0, y0)
        warped = cv2.warpAffine(
            spr.image, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        _over_into(frame[y0:y1, x0:x1], warped, float(min(opacity, 1.0)))
