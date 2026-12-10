"""Craftsman hand sprites: loading, appearance (nails, bracelet, ring), mirroring. Spec: docs/04 §5.

Roadmap task 3.1. Placement and motion (tasks 3.2+) build on `HandSpriteSet.styled`.

A sprite set lives in `<sprites_dir>/<model>/` and is produced by `scripts/hands/` (Blender + MPFB2,
CC0). `hands.json` lists the poses; every anchor is in sprite pixels (x right, y down) of the
pose's main image. The upper arm leaves the sprite through its bottom edge (`arm_exit`), so the arm
can be lengthened by repeating the last row (task 3.2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from stringart.config import HandStyleConfig
from stringart.generator.darkness import hex_to_linear_rgb, linear_to_srgb, srgb_to_linear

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
