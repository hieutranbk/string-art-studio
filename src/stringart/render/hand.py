"""The craftsman's threading hand (docs/04 §5). Roadmap tasks:

- 3.1 sprites and styles (`HandSpriteSet`: nails, bracelet, ring, left-hand mirroring);
- 3.2 placement (`HandRig`: shoulder anchor, rotation about the fingertip with a turn-rate limit,
  dominant/switching hand, reach and lift scale, arm extended to the frame edge);
- 3.3 gesture per line (`LineGesture`, `HandMotion`: tug -> carry -> wrap, poses, human variation,
  optional thread feeding and micro pauses);
- 3.4 free thread to the spool (`free_thread_points`; the taut thread lives in render.canvas);
- 3.5 fast lines (`HandAnimator`: rim-gliding spring, motion blur, fade);
- 3.6 drop shadow and drawing after the camera (`HandRig.draw`, `ShadowSpec`, high-detail sprites);
- 3.7 intro knot / outro tie-off and leave (`HandMotion`), optional `SupportHand`.

A sprite set lives in `<sprites_dir>/<model>/` and is produced by `scripts/hands/` (Blender + MPFB2,
CC0). `hands.json` lists the poses; every anchor is in sprite pixels (x right, y down) of the
pose's main image. Version 2 sets (task 5.7) are `relightable`: every pose and accessory layer also
has albedo / normal / surface maps and `shading` holds the fitted coefficients
(`stringart.render.relight`); version 1 sets (no maps) still load. The upper arm leaves the sprite
through its bottom edge (`arm_exit`), so the arm is lengthened by repeating the last row
(cv2 BORDER_REPLICATE) so it always reaches the frame edge.

Version 3 sets (task 5.9) are layered: the poses hold only the hand and the wrist half of the
forearm (faded out along it) and `arms` holds reach levels, the whole arm up to the shoulder rendered
with the elbow bent by different amounts (Blender IK, one shared forearm). The rig picks the level
whose shoulder reaches the configured shoulder anchor and draws the hand over it, aligned on the
wrist and elbow; only the level's upper arm end is still extended by BORDER_REPLICATE. `sequences`
lists finger frames that the motion steps through by phase progress (wrap, tug).
"""

from __future__ import annotations

import json
import warnings
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from numba import njit, prange
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from stringart.config import HandsConfig, HandStyleConfig
from stringart.generator.darkness import hex_to_linear_rgb, linear_to_srgb, srgb_to_linear
from stringart.render.camera import HIRES_MIN_ZOOM, ease_in_out
from stringart.render.relight import (
    DIFFUSE_TERMS,
    SPECULAR_TERMS,
    PackedRelight,
    RelightLayer,
    RelightMaps,
    ShadingModel,
    light_coefficients,
    resize_layer,
)
from stringart.render.scene import SceneGeometry
from stringart.render.view import local_affine

if TYPE_CHECKING:
    from stringart.render.hand_tilt import TiltDrawer
    from stringart.render.view import TiltView

REQUIRED_POSES = ("pinch", "pinch_reach", "wrap_a", "wrap_b", "tug", "rest")
# finger frames per phase when the set has no `sequences` (v1 / v2): the old two-pose wrap
DEFAULT_SEQUENCES: dict[str, tuple[str, ...]] = {"wrap": ("wrap_a", "wrap_b"), "tug": ("tug",)}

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


class _RelightMeta(_Meta):
    albedo: str
    normal: str
    surface: str
    height_scale: float = Field(gt=0)


class _Layer(_Meta):
    file: str
    offset: tuple[int, int]
    relight: _RelightMeta | None = None


class _ShadingMeta(_Meta):
    shininess: float = Field(gt=0)
    diffuse: list[list[float]]
    specular: list[list[float]]
    fit_error: float = 0.0

    def model(self) -> ShadingModel:
        d, sp = np.asarray(self.diffuse, np.float64), np.asarray(self.specular, np.float64)
        if d.shape != (3, len(DIFFUSE_TERMS)) or sp.shape != (3, len(SPECULAR_TERMS)):
            raise ValueError(
                f"shading coefficients must be 3x{len(DIFFUSE_TERMS)} and 3x{len(SPECULAR_TERMS)}"
            )
        return ShadingModel(self.shininess, d, sp, self.fit_error)


class _ShadingSetMeta(_Meta):
    light_dir: tuple[float, float, float]
    normal_blur_px: float = 0.0
    hand: _ShadingMeta
    accessories: dict[str, _ShadingMeta] = Field(default_factory=dict)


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
    height_range_px: float | None = None
    elbow: tuple[float, float] | None = None  # v3: aligns the hand layer on the arm layers
    nails: _Layer | None = None
    accessories: dict[str, _Layer] = Field(default_factory=dict)
    relight: _RelightMeta | None = None
    ground: list[list[float]] | None = None  # tilted views (task 5.10): top-down px -> these px
    lift: dict[str, float] = Field(default_factory=dict)  # tilted views: anchor heights, top-down px


class _ArmMeta(_Meta):
    file: str
    size: tuple[int, int]
    bend_deg: float
    wrist: tuple[float, float]
    elbow: tuple[float, float]
    shoulder: tuple[float, float]
    arm_exit: tuple[float, float]
    arm_exit_width: int = Field(gt=0)
    light_dir: tuple[float, float, float]
    height_range_px: float | None = None
    relight: _RelightMeta | None = None
    ground: list[list[float]] | None = None  # tilted views (task 5.10)
    lift: dict[str, float] = Field(default_factory=dict)


class _ViewMeta(_Meta):
    tilt_deg: float
    azimuth_deg: float


class _SetMeta(_Meta):
    version: int = Field(default=1, ge=1, le=3)
    name: str
    hand: str
    source: str
    license: str
    light_from: str
    accessories: list[str]
    relightable: bool = False
    shading: _ShadingSetMeta | None = None
    poses: dict[str, _PoseMeta]
    arms: dict[str, _ArmMeta] = Field(default_factory=dict)
    sequences: dict[Literal["wrap", "tug"], list[str]] = Field(default_factory=dict)
    view: _ViewMeta | None = None  # tilted view sets (task 5.10)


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
    relight: RelightMaps | None = None  # v2 sets: maps of the main image
    accessory_relight: dict[str, RelightMaps] = field(default_factory=dict)  # same grid as the layer
    elbow: tuple[float, float] | None = None  # v3 (layered): elbow joint, usually outside the image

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
            relight=None if self.relight is None else self.relight.mirrored(),
            accessory_relight={k: m.mirrored() for k, m in self.accessory_relight.items()},
            elbow=None if self.elbow is None else fx(self.elbow),
        )


@dataclass
class HandArm:
    """One reach level of a layered (v3) set: the arm from mid forearm to the shoulder cut, leaving
    through the bottom edge. Anchors in its own pixels; `light_dir` is the render light in them."""

    name: str
    image: np.ndarray  # straight uint8 RGBA
    bend_deg: float
    wrist: tuple[float, float]
    elbow: tuple[float, float]
    shoulder: tuple[float, float]
    arm_exit: tuple[float, float]
    light_dir: tuple[float, float, float]
    relight: RelightMaps | None = None

    def mirrored(self) -> HandArm:
        """Left arm: flip horizontally."""
        w = self.image.shape[1]

        def fx(p: tuple[float, float]) -> tuple[float, float]:
            return (w - 1 - p[0], p[1])

        lx, ly, lz = self.light_dir
        return HandArm(
            self.name,
            self.image[:, ::-1].copy(),
            self.bend_deg,
            fx(self.wrist),
            fx(self.elbow),
            fx(self.shoulder),
            fx(self.arm_exit),
            (-lx, ly, lz),
            None if self.relight is None else self.relight.mirrored(),
        )


def _read_png(path: Path) -> np.ndarray:
    try:
        return np.asarray(Image.open(path).convert("RGBA"))
    except (OSError, ValueError) as e:
        raise HandAssetError(f"cannot read {path}: {e}") from e


def _inside(p: tuple[float, float], w: int, h: int) -> bool:
    return 0 <= p[0] <= w - 1 and 0 <= p[1] <= h - 1


def _read_relight(directory: Path, meta: _RelightMeta, size: tuple[int, int], what: str) -> RelightMaps:
    arrs = []
    for key in ("albedo", "normal", "surface"):
        arr = _read_png(directory / getattr(meta, key))
        if (arr.shape[1], arr.shape[0]) != tuple(size):
            raise HandAssetError(f"{what}: {key} map is {arr.shape[1]}x{arr.shape[0]}, expected {size}")
        arrs.append(arr)
    return RelightMaps(*arrs, height_scale=meta.height_scale)


@dataclass(frozen=True)
class SetShading:
    """Shading coefficients of a relightable set (`stringart.render.relight`)."""

    light_dir: tuple[float, float, float]  # light of the beauty render: sprite space, towards the light
    hand: ShadingModel
    accessories: dict[str, ShadingModel]

    def mirrored(self) -> SetShading:
        """The left-hand set sees the same scene light mirrored in x."""
        lx, ly, lz = self.light_dir
        return SetShading((-lx, ly, lz), self.hand, self.accessories)


class HandSpriteSet:
    """All poses of one hand model (right hand as rendered; `left()` mirrors)."""

    def __init__(
        self,
        name: str,
        poses: dict[str, HandPose],
        accessories: list[str],
        license: str,
        shading: SetShading | None = None,
        arms: dict[str, HandArm] | None = None,
        sequences: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.name = name
        self.poses = poses
        self.accessories = accessories
        self.license = license
        self.shading = shading
        self.arms = arms or {}  # v3: reach levels (task 5.9)
        self.sequences = {**DEFAULT_SEQUENCES, **(sequences or {})}
        # task 5.8: packed relight data per (side, pose, style, size), filled by HandRig
        self.relight_cache: dict[tuple, PackedRelight] = {}

    @property
    def relightable(self) -> bool:
        """True for v2 sets with relighting maps on every pose."""
        return self.shading is not None

    @property
    def layered(self) -> bool:
        """True for v3 sets: hand layers drawn over reach-level arm layers."""
        return bool(self.arms)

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
        shading = None
        if meta.relightable:
            if meta.shading is None:
                raise HandAssetError(f"{meta_path}: relightable set without shading coefficients")
            if any(pm.relight is None for pm in meta.poses.values()):
                raise HandAssetError(f"{meta_path}: relightable set with a pose missing its relight maps")
            try:
                shading = SetShading(
                    tuple(meta.shading.light_dir),
                    meta.shading.hand.model(),
                    {k: v.model() for k, v in meta.shading.accessories.items()},
                )
            except ValueError as e:
                raise HandAssetError(f"{meta_path}: {e}") from e
        layered = bool(meta.arms)
        for seq, names in meta.sequences.items():
            unknown = [n for n in names if n not in meta.poses]
            if not names or unknown:
                raise HandAssetError(f"{meta_path}: sequence {seq!r} has unknown or no poses {unknown}")
        poses = {}
        for name, pm in meta.poses.items():
            img = _read_png(directory / pm.file)
            h, w = img.shape[:2]
            if (w, h) != tuple(pm.size):
                raise HandAssetError(f"{name}: image is {w}x{h}, hands.json says {pm.size}")
            for key in ("fingertip", "thread_exit", "wrist", "arm_exit"):
                if not _inside(getattr(pm, key), w, h):
                    raise HandAssetError(f"{name}: {key} {getattr(pm, key)} outside the {w}x{h} sprite")
            if layered and pm.elbow is None:
                raise HandAssetError(f"{name}: a layered set needs the elbow of every pose")
            if not layered and img[-1, :, 3].max() < 128:
                raise HandAssetError(f"{name}: the arm must leave the sprite through the bottom edge")
            nails, noff = None, (0, 0)
            if pm.nails is not None:
                nails, noff = _read_png(directory / pm.nails.file), tuple(pm.nails.offset)
            accs, acc_relight = {}, {}
            for acc, layer in pm.accessories.items():
                arr = _read_png(directory / layer.file)
                accs[acc] = (arr, tuple(layer.offset))
                if shading is not None and layer.relight is not None:
                    if acc not in shading.accessories:
                        raise HandAssetError(f"{meta_path}: no shading coefficients for accessory {acc!r}")
                    acc_relight[acc] = _read_relight(
                        directory, layer.relight, (arr.shape[1], arr.shape[0]), f"{name}.{acc}"
                    )
            relight = None
            if shading is not None and pm.relight is not None:
                relight = _read_relight(directory, pm.relight, (w, h), name)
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
                relight=relight,
                accessory_relight=acc_relight,
                elbow=None if pm.elbow is None else tuple(pm.elbow),
            )
        arms = {}
        for name, am in meta.arms.items():
            img = _read_png(directory / am.file)
            h, w = img.shape[:2]
            if (w, h) != tuple(am.size):
                raise HandAssetError(f"{name}: image is {w}x{h}, hands.json says {am.size}")
            for key in ("elbow", "arm_exit"):  # the wrist lies under the hand layer, outside
                if not _inside(getattr(am, key), w, h):
                    raise HandAssetError(f"{name}: {key} {getattr(am, key)} outside the {w}x{h} sprite")
            if am.ground is None and img[-1, :, 3].max() < 128:  # tilted arms end at a cut line
                raise HandAssetError(f"{name}: the arm must leave the sprite through the bottom edge")
            relight = None
            if shading is not None:
                if am.relight is None:
                    raise HandAssetError(f"{meta_path}: relightable set with arm {name} missing its maps")
                relight = _read_relight(directory, am.relight, (w, h), name)
            arms[name] = HandArm(
                name,
                img,
                am.bend_deg,
                tuple(am.wrist),
                tuple(am.elbow),
                tuple(am.shoulder),
                tuple(am.arm_exit),
                tuple(am.light_dir),
                relight,
            )
        sequences = {k: tuple(v) for k, v in meta.sequences.items()}
        return cls(meta.name, poses, list(meta.accessories), meta.license, shading, arms, sequences)

    def left(self) -> HandSpriteSet:
        """The same set mirrored into a left hand."""
        return HandSpriteSet(
            self.name,
            {k: p.mirrored() for k, p in self.poses.items()},
            self.accessories,
            self.license,
            None if self.shading is None else self.shading.mirrored(),
            {k: a.mirrored() for k, a in self.arms.items()},
            self.sequences,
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


def _polish(nails: np.ndarray, sel: np.ndarray, style: HandStyleConfig) -> tuple[np.ndarray, np.ndarray]:
    """Linear polish colour (N, 3) and its opacity (N, 1) on the selected nail pixels."""
    tip = nails[..., 1][sel].astype(np.float32) / 255.0
    finger = np.rint(nails[..., 2][sel] / 51.0)
    a = (nails[..., 3][sel].astype(np.float32) / 255.0)[:, None]
    if style.nails == "french":
        polish = np.array(hex_to_linear_rgb(FRENCH_BASE), dtype=np.float32)[None, :]
        tip_rgb = np.array(hex_to_linear_rgb(FRENCH_TIP), dtype=np.float32)[None, :]
        color = polish * (1 - tip[:, None]) + tip_rgb * tip[:, None]
        a = a * (FRENCH_BASE_OPACITY + (1 - FRENCH_BASE_OPACITY) * tip[:, None])
    else:
        color = _polish_rgb(style, finger)
    return color, a


def paint_nail_albedo(
    albedo: np.ndarray, nails: np.ndarray, offset: tuple[int, int], style: HandStyleConfig
) -> None:
    """Polish colour blended onto an albedo map (uint8 RGBA, sRGB, in place) for relighting."""
    if style.nails == "natural":
        return
    ox, oy = offset
    h, w = nails.shape[:2]
    region = albedo[oy : oy + h, ox : ox + w]
    sel = nails[..., 3] > 0
    if not sel.any():
        return
    color, a = _polish(nails, sel, style)
    base = srgb_to_linear(region[..., :3][sel].astype(np.float32) / 255.0)
    out = base * (1 - a) + np.clip(color, 0, 1) * a
    region[..., :3][sel] = np.clip(np.rint(linear_to_srgb(out) * 255.0), 0, 255).astype(np.uint8)


def relight_layer(
    pose: HandPose, style: HandStyleConfig, styled: np.ndarray, shading: SetShading
) -> RelightLayer:
    """Full-resolution light coefficients of a styled pose (`stringart.render.relight`).

    `styled` is `style_pose(pose, style)` (premultiplied uint8); its alpha is the coverage. The
    colour term is added at the prepared size (`PackedRelight.build`). The hand's albedo gets the
    nail polish first; the visible accessory layers (same choice as `style_pose`) are blended over
    the hand's coefficients by their alpha, and their normal / shininess take over where they
    cover more than half of a pixel."""
    if pose.relight is None:
        raise HandAssetError(f"pose {pose.name} has no relight maps")
    maps = pose.relight
    if pose.nails is not None:
        albedo = maps.albedo.copy()
        paint_nail_albedo(albedo, pose.nails, pose.nails_offset, style)
        maps = RelightMaps(albedo, maps.normal, maps.surface, maps.height_scale)
    k_sun, k_half = light_coefficients(maps, shading.hand)
    normal = maps.normals()
    shin = np.full(normal.shape[:2], shading.hand.shininess, np.float32)
    layers = ([style.bracelet] if style.bracelet != "none" else []) + (["ring"] if style.ring else [])
    for acc in layers:
        if acc not in pose.accessory_relight or acc not in shading.accessories:
            continue
        am = pose.accessory_relight[acc]
        ox, oy = pose.accessories[acc][1]
        h, w = am.albedo.shape[:2]
        sl = (slice(oy, oy + h), slice(ox, ox + w))
        a = (pose.accessories[acc][0][..., 3].astype(np.float32) / 255.0)[..., None]
        ks, kh = light_coefficients(am, shading.accessories[acc])
        k_sun[sl] = k_sun[sl] * (1 - a) + ks * a
        k_half[sl] = k_half[sl] * (1 - a) + kh * a
        top = a[..., 0] >= 0.5
        normal[sl][top] = am.normals()[top]
        shin[sl][top] = shading.accessories[acc].shininess
    return RelightLayer(k_sun, k_half, normal, shin, styled[..., 3].astype(np.float32) / 255.0)


def arm_relight_layer(arm: HandArm, shading: SetShading) -> RelightLayer:
    """Full-resolution light coefficients of an arm layer (skin: the hand's shading model)."""
    if arm.relight is None:
        raise HandAssetError(f"arm {arm.name} has no relight maps")
    k_sun, k_half = light_coefficients(arm.relight, shading.hand)
    normal = arm.relight.normals()
    shin = np.full(normal.shape[:2], shading.hand.shininess, np.float32)
    return RelightLayer(k_sun, k_half, normal, shin, arm.image[..., 3].astype(np.float32) / 255.0)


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
    base = srgb_to_linear(region[..., :3][sel].astype(np.float32) / 255.0)
    ref = max(float(np.percentile(shade, 85)), 1e-3)
    diffuse = np.minimum(shade / ref, 1.0)[:, None]
    spec = (np.maximum(shade - ref, 0.0) * POLISH_SPECULAR)[:, None]
    color, a = _polish(nails, sel, style)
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
ARM_CROSSFADE_S = 0.1  # layered sets: cross-fade between reach levels
ARM_DOWN_MARGIN = 1.04  # a shorter reach level is taken once it reaches 4% past the shoulder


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
    relight: PackedRelight | None = None  # task 5.8: per-frame relighting data (None: baked light)
    elbow: tuple[float, float] | None = None  # layered sets: aligns the arm layers


@dataclass(frozen=True)
class PreparedArm:
    """A reach level pre-scaled like the hand sprites (premultiplied uint8 RGBA), anchors scaled."""

    image: np.ndarray
    wrist: tuple[float, float]
    elbow: tuple[float, float]
    shoulder: tuple[float, float]
    arm_exit: tuple[float, float]
    relight: PackedRelight | None = None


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
    heading_deg: float = 0.0  # filtered direction fingertip -> shoulder (image coordinates)
    anchor: tuple[float, float] = (0.0, 0.0)  # frame position of the arm exit (shared by all poses)
    arm: str | None = None  # layered sets: reach level drawn under the hand
    arm_from: str | None = None  # reach level being faded out
    arm_blend: float = 1.0  # weight of `arm` (1 - arm_blend for arm_from)
    view: tuple[int, int | None, float] | None = None  # tilted views: (azimuth, fading out, blend)


def placement_matrix(
    src: tuple[float, float], dst: tuple[float, float], angle_deg: float, scale: float
) -> np.ndarray:
    """2x3 affine p -> dst + scale * R(angle) (p - src); R adds `angle` to atan2 angles (y down)."""
    a = np.radians(angle_deg)
    c, s = np.cos(a) * scale, np.sin(a) * scale
    lin = np.array([[c, -s], [s, c]])
    off = np.asarray(dst, float) - lin @ np.asarray(src, float)
    return np.hstack([lin, off[:, None]])


def similarity(
    a0: tuple[float, float], a1: tuple[float, float], b0: tuple[float, float], b1: tuple[float, float]
) -> np.ndarray:
    """2x3 rotation + uniform scale + translation taking a0 -> b0 and a1 -> b1."""
    va, vb = np.subtract(a1, a0), np.subtract(b1, b0)
    k = float(np.hypot(*vb) / max(np.hypot(*va), 1e-12))
    r = float(np.arctan2(vb[1], vb[0]) - np.arctan2(va[1], va[0]))
    lin = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]) * k
    return np.hstack([lin, (np.asarray(b0, float) - lin @ np.asarray(a0, float))[:, None]])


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


@njit(cache=True, parallel=True)
def _under_into(top: np.ndarray, below: np.ndarray) -> None:
    """top (premultiplied uint8 RGBA) <- top over `below` (premultiplied), in place."""
    h, w = top.shape[0], top.shape[1]
    for y in prange(h):
        for x in range(w):
            b = below[y, x, 3]
            if b == 0:
                continue
            k = 1.0 - top[y, x, 3] / 255.0
            if k <= 0.0:
                continue
            for c in range(4):
                v = top[y, x, c] + below[y, x, c] * k
                if v > 255.0:
                    v = 255.0
                top[y, x, c] = np.uint8(v + 0.5)


@njit(cache=True, parallel=True)
def _shadow_into(dst: np.ndarray, shadow: np.ndarray, strength: float) -> None:
    """dst RGB *= 1 - strength * shadow / 255 (soft drop shadow, in place)."""
    h, w = dst.shape[0], dst.shape[1]
    for y in prange(h):
        for x in range(w):
            s = shadow[y, x]
            if s == 0:
                continue
            f = 1.0 - strength * s / 255.0
            for c in range(3):
                dst[y, x, c] = np.uint8(dst[y, x, c] * f + 0.5)


@dataclass(frozen=True)
class ShadowSpec:
    """Drop shadow of the hand in output pixels (docs/04 §5.7)."""

    offset: tuple[float, float]
    sigma: float
    opacity: float


def compose_affine(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """2x3 affine outer o inner (apply inner first)."""
    o = np.vstack([outer, [0.0, 0.0, 1.0]])
    i = np.vstack([inner, [0.0, 0.0, 1.0]])
    return (o @ i)[:2]


class HandRig:
    """Places the craftsman hand: shoulder anchor, rotation about the fingertip, size (docs/04 §5.3)."""

    def __init__(
        self,
        cfg: HandsConfig,
        geometry: SceneGeometry,
        frame_size: tuple[int, int],
        sprites: HandSpriteSet | None = None,
        detail: float = 1.0,
        view: TiltView | None = None,
    ) -> None:
        """`detail` > 1 adds a second, sharper sprite level used while the camera zooms in (>= 1.25x).
        `view` (3/4 tilted scenes, task 5.10): the hand is placed on the plane canvas as usual and
        drawn with the tilted sprite set (`render.hand_tilt`) through the view's homography."""
        self.cfg = cfg
        self.geometry = geometry
        self.w, self.h = frame_size
        self.detail = max(float(detail), 1.0)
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
        # task 5.9, layered sets: reach level per side (current, fading out, switch time)
        self.layered = self.sprites.layered
        self._arm_state: dict[str, tuple[str | None, str | None, float]] = {}
        self._arms_prepared: dict[tuple[str, str, int], PreparedArm] = {}
        self._arm_maps: dict[tuple[str, str, str, int], np.ndarray] = {}
        self._arm_geoms: dict[tuple[str, str], tuple[float, float]] = {}
        self._sets: dict[str, HandSpriteSet] = {"right": self.sprites}
        self._styled: dict[str, dict[str, np.ndarray]] = {}
        self._prepared: dict[tuple[str, str, int], PreparedSprite] = {}
        # task 5.8: relight sprites for the scene light (the hand shadow's direction)
        self.light_world = scene_light(cfg, self.sprites) if cfg.relight and view is None else None
        self._lit: OrderedDict[tuple[str, str, int, int], np.ndarray] = OrderedDict()
        pins = np.asarray(geometry.pins_xy, float)
        self._reach_range: dict[str, tuple[float, float]] = {}
        for side, (sx, sy) in cfg.shoulder_anchors.items():
            d = np.hypot(pins[:, 0] - sx, pins[:, 1] - sy)
            self._reach_range[side] = (float(d.min()), float(d.max()))
        self.view = view
        self.tilt: TiltDrawer | None = None
        if view is not None:
            from stringart.render.hand_tilt import TiltDrawer, TiltHandSet

            if not self.layered:
                raise HandAssetError("tilted views need a layered (v3) hand sprite set")
            tset = TiltHandSet.find(cfg.sprites_dir / cfg.model, view.tilt_deg)
            self.tilt = TiltDrawer(self, tset, view)

    # ------------------------------------------------------------ sprites

    def sprite(self, side: str, pose: str, level: int = 0) -> PreparedSprite:
        """Styled pose pre-scaled to the frame (level 0) or to `detail` x the frame (level 1), cached.
        Placements are always expressed in level-0 sprite pixels."""
        key = (side, pose, level)
        if key not in self._prepared:
            self._set(side)
            if side not in self._styled:
                self._styled[side] = self._sets[side].styled(self.cfg.style)
            src = self._styled[side][pose]
            meta = self._sets[side].poses[pose]
            k = self.base_scale * (self.detail if level else 1.0)
            nw, nh = max(1, int(round(src.shape[1] * k))), max(1, int(round(src.shape[0] * k)))
            interp = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
            img = cv2.resize(src, (nw, nh), interpolation=interp)
            kx, ky = nw / src.shape[1], nh / src.shape[0]

            def sc(p: tuple[float, float]) -> tuple[float, float]:
                return ((p[0] + 0.5) * kx - 0.5, (p[1] + 0.5) * ky - 0.5)

            tip = sc(meta.fingertip)
            ex = sc(meta.arm_exit) if self.layered else (sc(meta.arm_exit)[0], nh - 1.0)
            img.setflags(write=False)
            relight = None
            shading = self._sets[side].shading
            if self.light_world is not None and shading is not None and meta.relight is not None:
                # shared by every rig on this (cached) sprite set: tests and the UI build many rigs
                ck = (side, pose, self.cfg.style.model_dump_json(), nw, nh)
                relight = self.sprites.relight_cache.get(ck)
                if relight is None:
                    full = relight_layer(meta, self.cfg.style, src, shading)
                    relight = PackedRelight.build(resize_layer(full, (nw, nh)), img, shading.light_dir)
                    self.sprites.relight_cache[ck] = relight
            self._prepared[key] = PreparedSprite(
                image=img,
                fingertip=tip,
                thread_exit=sc(meta.thread_exit),
                wrist=sc(meta.wrist),
                arm_exit=ex,
                arm_direction_deg=float(np.degrees(np.arctan2(ex[1] - tip[1], ex[0] - tip[0]))),
                scale=1.0,
                relight=relight,
                elbow=None if meta.elbow is None else sc(meta.elbow),
            )
        return self._prepared[key]

    def _set(self, side: str) -> HandSpriteSet:
        if side not in self._sets:
            self._sets[side] = self.sprites.left() if side == "left" else self.sprites
        return self._sets[side]

    def arm_sprite(self, side: str, name: str, level: int = 0) -> PreparedArm:
        """Reach level `name` scaled like the hand sprites of `level` (cached); relit like them."""
        key = (side, name, level)
        if key not in self._arms_prepared:
            hs = self._set(side)
            arm, ref = hs.arms[name], hs.poses[REF_POSE]
            if ref.elbow is None:
                raise HandAssetError(f"pose {REF_POSE} has no elbow anchor")
            ratio = float(
                np.hypot(*np.subtract(ref.elbow, ref.wrist)) / np.hypot(*np.subtract(arm.elbow, arm.wrist))
            )
            k = self.base_scale * ratio * (self.detail if level else 1.0)
            src = np.clip(np.rint(to_premultiplied(arm.image) * 255.0), 0, 255).astype(np.uint8)
            nw, nh = max(1, int(round(src.shape[1] * k))), max(1, int(round(src.shape[0] * k)))
            img = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
            kx, ky = nw / src.shape[1], nh / src.shape[0]

            def sc(p: tuple[float, float]) -> tuple[float, float]:
                return ((p[0] + 0.5) * kx - 0.5, (p[1] + 0.5) * ky - 0.5)

            img.setflags(write=False)
            relight = None
            if self.light_world is not None and hs.shading is not None and arm.relight is not None:
                ck = (side, "arm", name, nw, nh)
                relight = self.sprites.relight_cache.get(ck)
                if relight is None:
                    full = arm_relight_layer(arm, hs.shading)
                    relight = PackedRelight.build(resize_layer(full, (nw, nh)), img, arm.light_dir)
                    self.sprites.relight_cache[ck] = relight
            self._arms_prepared[key] = PreparedArm(
                img, sc(arm.wrist), sc(arm.elbow), sc(arm.shoulder), (sc(arm.arm_exit)[0], nh - 1.0), relight
            )
        return self._arms_prepared[key]

    def arm_to_hand(self, side: str, pose: str, name: str, level: int = 0) -> np.ndarray:
        """2x3 affine: reach level `name` (level px) -> level-0 px of the hand sprite `pose`, aligned
        on the wrist and the elbow (the forearm both renders share)."""
        key = (side, pose, name, level)
        m = self._arm_maps.get(key)
        if m is None:
            hand, arm = self.sprite(side, pose), self.arm_sprite(side, name, level)
            if hand.elbow is None:
                raise HandAssetError(f"pose {pose} has no elbow anchor")
            m = similarity(arm.wrist, arm.elbow, hand.wrist, hand.elbow)
            self._arm_maps[key] = m
        return m

    def arm_geometry(self, side: str, name: str) -> tuple[float, float]:
        """(length, direction in degrees) from the reference pose's fingertip to the shoulder of reach
        level `name`, in level-0 sprite px."""
        key = (side, name)
        if key not in self._arm_geoms:
            ref = self.sprite(side, REF_POSE)
            sh = apply_affine(self.arm_to_hand(side, REF_POSE, name), self.arm_sprite(side, name).shoulder)
            v = np.subtract(sh, ref.fingertip)
            self._arm_geoms[key] = (float(np.hypot(*v)), float(np.degrees(np.arctan2(v[1], v[0]))))
        return self._arm_geoms[key]

    def _choose_arm(self, side: str, need: float, t: float) -> tuple[str, str | None, float]:
        """Reach level for a fingertip `need` level-0 px from the shoulder: the shortest one that
        reaches it (else the longest), with hysteresis; cross-fades over ARM_CROSSFADE_S."""
        reach = {a: self.arm_geometry(side, a)[0] for a in self._set(side).arms}
        order = sorted(reach, key=lambda a: reach[a])
        fits = [a for a in order if reach[a] >= need]
        best = fits[0] if fits else order[-1]
        cur, prev, t0 = self._arm_state.get(side, (None, None, 0.0))
        if cur is None:
            cur, prev = best, None
        elif best != cur and (reach[best] > reach[cur] or reach[best] >= need * ARM_DOWN_MARGIN):
            prev, cur, t0 = cur, best, t
        blend = 1.0 if prev is None else float(np.clip((t - t0) / ARM_CROSSFADE_S, 0.0, 1.0))
        if blend >= 1.0:
            prev = None
        self._arm_state[side] = (cur, prev, t0)
        return cur, prev, blend

    def arm_world(self, placement: HandPlacement, name: str, level: int = 0) -> np.ndarray:
        """2x3 affine: reach level `name` (level px) -> frame px. Built on the reference pose, which
        shares the placement's arm anchor, rotation and size, so the arm stays put when the hand
        pose changes."""
        ref = self.sprite(placement.side, REF_POSE)
        m = placement_matrix(ref.arm_exit, placement.anchor, placement.angle_deg, placement.scale * ref.scale)
        return compose_affine(m, self.arm_to_hand(placement.side, REF_POSE, name, level))

    def light_in_sprite(self, placement: HandPlacement) -> tuple[float, float, float] | None:
        """Scene light turned into the sprite's own frame (towards the light), azimuth rounded to
        `LIGHT_STEP_DEG`; None without relighting."""
        return self._light_for(placement.matrix)

    def _light_for(self, m: np.ndarray) -> tuple[float, float, float] | None:
        """Scene light in the frame of a sprite drawn with the 2x3 sprite -> world affine `m`."""
        if self.light_world is None:
            return None
        phi = np.arctan2(m[1, 0], m[0, 0])  # sprite -> world rotation (y down)
        lx, ly, lz = self.light_world
        c, s = np.cos(phi), np.sin(phi)
        sx, sy = c * lx + s * ly, -s * lx + c * ly
        az = np.radians(np.round(np.degrees(np.arctan2(sy, sx)) / LIGHT_STEP_DEG) * LIGHT_STEP_DEG)
        r = float(np.hypot(lx, ly))
        return (r * float(np.cos(az)), r * float(np.sin(az)), lz)

    def sprite_image(self, placement: HandPlacement, level: int = 0) -> np.ndarray:
        """The prepared sprite of `placement`, relit for the scene light when available (cached)."""
        spr = self.sprite(placement.side, placement.pose, level)
        return self._lit_image(
            spr.image, spr.relight, placement.matrix, (placement.side, placement.pose, level)
        )

    def arm_image(self, placement: HandPlacement, name: str, level: int = 0) -> np.ndarray:
        """Reach level `name` of `placement`, relit for the scene light when available (cached)."""
        spr = self.arm_sprite(placement.side, name, level)
        m = self.arm_world(placement, name)
        return self._lit_image(spr.image, spr.relight, m, (placement.side, f"arm:{name}", level))

    def _lit_image(
        self, image: np.ndarray, relight: PackedRelight | None, m: np.ndarray, key: tuple
    ) -> np.ndarray:
        light = self._light_for(m)
        if relight is None or light is None:
            return image
        az = int(round(np.degrees(np.arctan2(light[1], light[0]))))
        k = (*key, az)
        img = self._lit.get(k)
        if img is None:
            img = relight.render(light)
            self._lit[k] = img
            if len(self._lit) > LIT_CACHE:
                self._lit.popitem(last=False)
        else:
            self._lit.move_to_end(k)
        return img

    # ------------------------------------------------------------ placement

    def shoulder(self, side: str, xy: tuple[float, float], scale: float = 1.0) -> tuple[float, float]:
        """Shoulder for a fingertip at xy. Layered sets have a real arm length: when the fingertip
        comes closer to the anchor than the most bent reach level (measured along the board centre ->
        anchor direction), the shoulder moves back by the difference, as a person leans back; so a
        hand leaving the frame past its shoulder anchor keeps its arm pointing away from the board."""
        sx, sy = self.cfg.shoulder_anchors[side]
        if not self.layered:
            return float(sx), float(sy)
        v = np.array([sx, sy], float) - np.asarray(self.geometry.center, float)
        v /= max(float(np.hypot(*v)), 1e-12)
        shortest = min(self.arm_geometry(side, a)[0] for a in self._set(side).arms)
        dmin = shortest * scale * self.sprite(side, REF_POSE).scale
        along = float((np.array([sx, sy]) - np.asarray(xy, float)) @ v)
        push = max(dmin - along, 0.0)
        return float(sx + v[0] * push), float(sy + v[1] * push)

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
        angle_offset_deg: float = 0.0,
        scale_mul: float = 1.0,
        blend_from: str | None = None,
        blend: float = 1.0,
    ) -> HandPlacement:
        """Placement with the fingertip at xy (frame px) at time t; call once per frame, in order.

        Sprites are anchored on the arm, which is the same in every pose (one forearm in the Blender
        rig): all poses share one rotation (the filtered heading fingertip -> shoulder minus the
        reference wrist -> arm-exit direction), so a pose change never rotates or doubles the arm.
        While cross-fading from `blend_from` (weight 1 - blend), the arm anchor is placed so that the
        blended fingertip is at xy; at blend = 1 the pose's fingertip is exactly at xy."""
        side = side or self.selector.side
        lift = 1.0 + LIFT_SCALE * float(np.clip(height, 0.0, 1.0))
        s = (REACH_SCALE[0] + (REACH_SCALE[1] - REACH_SCALE[0]) * self.reach(side, xy)) * lift * scale_mul
        ref = self.sprite(side, REF_POSE)
        sx, sy = self.shoulder(side, xy, s)
        raw = float(np.degrees(np.arctan2(sy - xy[1], sx - xy[0])))
        arm, arm_from, arm_blend = None, None, 1.0
        if self.layered:  # the reach level whose shoulder lies on the line to the shoulder anchor
            need = float(np.hypot(sx - xy[0], sy - xy[1])) / (s * ref.scale)
            arm, arm_from, arm_blend = self._choose_arm(side, need, t)
            ref_dir = self.arm_geometry(side, arm)[1]
            # one filter on the sprite angle: a level change turns the hand within the rate limit too
            base = self._filters[side].update(wrap_deg(raw - ref_dir), t)
            heading = wrap_deg(base + ref_dir)
        else:
            ref_dir = float(
                np.degrees(np.arctan2(ref.arm_exit[1] - ref.wrist[1], ref.arm_exit[0] - ref.wrist[0]))
            )
            heading = self._filters[side].update(raw, t)
        angle = wrap_deg(heading - ref_dir + angle_offset_deg)
        offs = (
            [(pose, 1.0)]
            if blend_from is None or blend >= 1.0
            else [(blend_from, 1.0 - blend), (pose, blend)]
        )
        o = np.zeros(2)
        for q, w in offs:
            sq = self.sprite(side, q)
            o += w * (np.asarray(sq.fingertip) - np.asarray(sq.arm_exit))
        a = np.radians(angle)
        k = s * ref.scale
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * k
        anchor = np.asarray(xy, float) - rot @ o
        pl = self._placement(
            side, pose, (float(xy[0]), float(xy[1])), heading, angle, s, anchor, arm, arm_from, arm_blend
        )
        if self.tilt is not None:  # task 5.10: the azimuth of the tilted sprites, with hysteresis
            pl = replace(pl, view=self.tilt.choose(pl, t))
        return pl

    def _placement(
        self,
        side: str,
        pose: str,
        xy: tuple[float, float],
        heading: float,
        angle: float,
        s: float,
        anchor: np.ndarray,
        arm: str | None = None,
        arm_from: str | None = None,
        arm_blend: float = 1.0,
    ) -> HandPlacement:
        spr = self.sprite(side, pose)
        m = placement_matrix(spr.arm_exit, (float(anchor[0]), float(anchor[1])), angle, s * spr.scale)
        return HandPlacement(
            side,
            pose,
            xy,
            angle,
            s,
            m,
            apply_affine(m, spr.thread_exit),
            heading,
            (float(anchor[0]), float(anchor[1])),
            arm,
            arm_from,
            arm_blend,
        )

    def with_pose(self, placement: HandPlacement, pose: str) -> HandPlacement:
        """The same arm placement (anchor, rotation, size) drawn with another pose; no filter update."""
        p = placement
        q = self._placement(
            p.side,
            pose,
            p.fingertip,
            p.heading_deg,
            p.angle_deg,
            p.scale,
            np.asarray(p.anchor),
            p.arm,
            p.arm_from,
            p.arm_blend,
        )
        return q if p.view is None else replace(q, view=p.view)

    def reset(self) -> None:
        """Forget angle/pose state (e.g. after a cut)."""
        for f in self._filters.values():
            f.reset()
        self._reaching = {"left": False, "right": False}
        self._arm_state = {}
        if self.tilt is not None:
            self.tilt.reset()

    # ------------------------------------------------------------ drawing

    def _level_matrix(
        self, placement: HandPlacement, level: int, camera: np.ndarray | None
    ) -> tuple[np.ndarray, PreparedSprite]:
        """Affine level-`level` sprite px -> output px (camera o placement o level rescale)."""
        spr = self.sprite(placement.side, placement.pose, level)
        m = placement.matrix
        if level:
            base = self.sprite(placement.side, placement.pose, 0)
            rx = base.image.shape[1] / spr.image.shape[1]
            ry = base.image.shape[0] / spr.image.shape[0]
            down = np.array([[rx, 0.0, 0.5 * rx - 0.5], [0.0, ry, 0.5 * ry - 0.5]])
            m = compose_affine(m, down)
        if camera is not None:
            m = compose_affine(camera, m)
        return m, spr

    def _arm_matrix(
        self, placement: HandPlacement, name: str, level: int, camera: np.ndarray | None
    ) -> np.ndarray:
        """Affine level-`level` arm px -> output px."""
        m = self.arm_world(placement, name, level)
        return m if camera is None else compose_affine(camera, m)

    def _roi(self, m: np.ndarray, image: np.ndarray, extend: bool = True) -> tuple[int, int, int, int] | None:
        """Output rectangle covered by `image` warped by `m`; `extend`: plus its bottom edge repeated
        down to the frame border (BORDER_REPLICATE)."""
        h, w = image.shape[:2]
        corners = [apply_affine(m, p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
        down = np.array([m[0, 1], m[1, 1]])
        down = down / max(float(np.hypot(*down)), 1e-12) * float(np.hypot(self.w, self.h))
        tail = [(c[0] + down[0], c[1] + down[1]) for c in corners[2:]] if extend else []
        pts = np.array(corners + tail)
        x0, y0 = (int(v) - 1 for v in np.floor(pts.min(axis=0)))
        x1, y1 = (int(v) + 2 for v in np.ceil(pts.max(axis=0)))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        return None if x0 >= x1 or y0 >= y1 else (x0, y0, x1, y1)

    def draw(
        self,
        frame: np.ndarray,
        layers: list[tuple[HandPlacement, float]],
        opacity: float = 1.0,
        camera: np.ndarray | None = None,
        zoom: float = 1.0,
        shadow: ShadowSpec | None = None,
    ) -> None:
        """Draw the hand over `frame` (opaque uint8 RGBA, in place).

        `layers` are placements cross-faded / motion-blurred with weights summing to 1 (the warped
        sprites are averaged, then composited once). `camera` (2x3, world -> output) draws in output
        space after the camera warp, with the sharper sprite level while `zoom` >= 1.25. The arm is
        extended past the sprite's bottom edge by repeating its last row, so it reaches the frame
        border. `shadow`: soft drop shadow from the blended alpha, under the hand. Tilted views:
        `camera` is the 3x3 plane canvas -> output homography (None: the view's own)."""
        layers = [(p, w) for p, w in layers if w > 1e-4]
        if not layers or opacity <= 0:
            return
        if self.tilt is not None:
            self.tilt.draw(frame, layers, opacity, camera, zoom, shadow)
            return
        level = 1 if (self.detail > 1.0 and zoom >= HIRES_MIN_ZOOM) else 0
        warps = [(*self._level_matrix(p, level, camera), w, p) for p, w in layers]
        arms: dict[tuple, list] = {}  # layered sets: the arm warps, merged when identical
        if self.layered:
            for p, w in layers:
                for name, wa in ((p.arm, w * p.arm_blend), (p.arm_from, w * (1.0 - p.arm_blend))):
                    if name is None or wa <= 1e-4:
                        continue
                    m = self._arm_matrix(p, name, level, camera)
                    key = (name, *np.round(m, 3).ravel())
                    if key in arms:
                        arms[key][1] += wa
                    else:
                        arms[key] = [m, wa, p, name]
        rois = [self._roi(m, spr.image, not self.layered) for m, spr, _, _ in warps]
        rois += [self._roi(m, self.arm_sprite(p.side, n, level).image) for m, _, p, n in arms.values()]
        rois = [r for r in rois if r is not None]
        if not rois:
            return
        x0, y0 = min(r[0] for r in rois), min(r[1] for r in rois)
        x1, y1 = max(r[2] for r in rois), max(r[3] for r in rois)
        if shadow is not None:  # room for the shifted, blurred shadow
            pad = int(np.ceil(np.hypot(*shadow.offset) + 3 * shadow.sigma)) + 2
            x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0)
            x1, y1 = min(x1 + pad, self.w), min(y1 + pad, self.h)
        hand_border = cv2.BORDER_CONSTANT if self.layered else cv2.BORDER_REPLICATE
        acc = self._warp_mean(
            [(self.sprite_image(p, level), m, w) for m, _, w, p in warps], (x0, y0, x1, y1), hand_border
        )
        if acc is None:
            return
        if arms:  # the hand layer over its arm
            arm_acc = self._warp_mean(
                [(self.arm_image(p, n, level), m, w) for m, w, p, n in arms.values()],
                (x0, y0, x1, y1),
                cv2.BORDER_REPLICATE,
            )
            if arm_acc is not None:
                _under_into(acc, arm_acc)
        roi = frame[y0:y1, x0:x1]
        if shadow is not None and shadow.opacity > 0:
            _shadow_into(roi, self._shadow_mask(acc[..., 3], shadow), float(min(shadow.opacity, 1.0)))
        _over_into(roi, acc, float(min(opacity, 1.0)))

    @staticmethod
    def _warp_mean(
        items: list[tuple[np.ndarray, np.ndarray, float]], roi: tuple[int, int, int, int], border: int
    ) -> np.ndarray | None:
        """Weighted mean of images warped into `roi` (x0, y0, x1, y1) by their output affines."""
        x0, y0, x1, y1 = roi
        acc: np.ndarray | None = None
        total = 0.0
        for img, m, w in items:
            mm = m.copy()
            mm[:, 2] -= (x0, y0)
            warped = cv2.warpAffine(img, mm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=border)
            if acc is None:
                acc, total = warped, w
            else:  # running weighted mean, uint8 SIMD
                acc = cv2.addWeighted(acc, total / (total + w), warped, w / (total + w), 0.0)
                total += w
        return acc

    @staticmethod
    def _shadow_mask(alpha: np.ndarray, shadow: ShadowSpec) -> np.ndarray:
        """Blurred, shifted alpha (uint8): blur at 1/SHADOW_BLUR_DOWNSCALE resolution, then upsample and
        shift in one warp."""
        h, w = alpha.shape
        f = SHADOW_BLUR_DOWNSCALE
        small = cv2.resize(alpha, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        if shadow.sigma > 0.3:
            small = cv2.GaussianBlur(small, (0, 0), shadow.sigma / f)
        sx, sy = w / small.shape[1], h / small.shape[0]
        m = np.array(
            [[sx, 0.0, 0.5 * sx - 0.5 + shadow.offset[0]], [0.0, sy, 0.5 * sy - 0.5 + shadow.offset[1]]]
        )
        return cv2.warpAffine(small, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def render_blend(
        self, frame: np.ndarray, layers: list[tuple[HandPlacement, float]], opacity: float = 1.0
    ) -> None:
        """Cross-fade several placements (no camera, no shadow)."""
        self.draw(frame, layers, opacity)

    def render(self, frame: np.ndarray, placement: HandPlacement, opacity: float = 1.0) -> None:
        """Draw one placement over `frame` (no camera, no shadow)."""
        self.draw(frame, [(placement, 1.0)], opacity)


# ============================================================================ gesture (task 3.3)

PX_UNIT_RADIUS = 450.0  # board outer radius at which the px constants below are defined (900 px board)
TUG_PX = 8.0  # tug pull length
TUG_EASE_POWER = 1.6  # > 1: the tug pulls fast (peak at ~35% of the phase) and releases slowly
CARRY_BULGE = (0.04, 0.08)  # lateral bulge of the carry path, fraction of its length
CARRY_HANDLE = 0.33  # Bezier handle length, fraction of the chord
PHASE_JITTER = 0.10  # +- relative jitter of each phase share
WRAP_RADIUS_JITTER = 0.15
WRAP_ENTRY_SPEED = 1.3  # wrap entry speed relative to the mean wrap speed
NOISE_PX = 1.5  # positional hand tremor amplitude
NOISE_ROT_DEG = 1.5
BREATH = 0.005  # +- scale
NOISE_FREQS_HZ = (0.7, 1.3, 2.1)
WRAP_NOISE_FACTOR = 0.4  # steadier hand while wrapping
POSE_CROSSFADE_S = 0.05  # 1-2 frames: longer fades show a double hand
REST_HEIGHT = 0.1  # resting hand: lifted a little off the board
REACH_POSE_AT = 0.65  # stateless pinch / pinch_reach threshold for a planned carry
FEED_PULL_PX = 140.0  # thread feeding: the carry first swings this far towards the spool (x px_unit)
MICRO_PAUSE_P = 0.12  # chance that a full-gesture line starts its carry after a short pause
MICRO_PAUSE_SHARE = 0.15  # pause length, share of the carry phase
SPEED_DROP_S = 0.15  # faster smoothing of the spring weight towards 0 when the outro is ahead
LINE_PHASES = ("tug", "carry", "wrap")
FULL_GESTURE_S = 0.30  # lines at least this long get the full tug-carry-wrap gesture (docs/04 §5.5)
WRAP_POSES_S = 0.15  # below: no pose changes within a line (pinch only)
FAST_LINE_S = 0.15  # at/below: the hand follows a spring along the rim instead of gesturing
# (docs/04 §5.5 had 0.08 s; at 30 fps a 0.1 s line is 3 frames and a board-wide carry jumps ~300 px a
# frame, so the spring takes over earlier)
FAST_BLEND_ON_S = 0.30  # the spring weight ramps in between this line duration and FAST_LINE_S
RIM_MAX_RAD_S = 2.5  # angular speed limit of the rim glide (~35 px/frame at 1080p, 30 fps)
RIM_RADIAL_TAU_S = 0.25  # radial spring towards the rim
RIM_TARGET_SMOOTH_S = 0.4  # smoothing of the target angle offset while gliding
SPEED_SMOOTH_S = 0.30  # smoothing of the gesture/spring weight (no jump when the timeline accelerates)
SPEED_LOOKAHEAD_S = 0.6  # the weight targets the fastest line of this upcoming window
SHORT_WRAP_RAD = np.pi / 2
FAST_HEIGHT = 0.3
SHUTTER = 0.5  # motion blur: fraction of the frame interval
BLUR_STEP_PX = 4.0  # one sub-frame sample per this much fingertip travel (x px_unit)
FADE_LPS = (60.0, 100.0)  # fast_mode: fade -> opacity 1 .. 0 between these lines per second
INTRO_ENTER_SHARE = 0.25  # intro: share spent bringing the hand in; the rest ties the knot
KNOT_LOOPS = 3  # turns of thread round the first pin (the knot)
TIE_LOOPS = 2  # turns round the last pin when tying off
KNOT_POSE = "wrap_a"
TIE_S = 0.5
WITHDRAW_S = 0.7
MIN_WITHDRAW_S = 0.3
CLEAN_HOLD_S = 2.0  # final frames without the hand (docs/04 §5.1, §11)
CHANGE_CLEAN_S = 0.3  # thread change (multicolor, task 5.16): the hand is out of frame this long
MIN_CHOREO_S = 0.4  # shorter intros keep the hand resting at the first pin
OFFSTAGE_EXTRA = 0.15  # beyond the shoulder anchor, x board diameter: the hand is fully out of frame
KNOT_RING_GAP_PX = 0.8  # knot ring radius = pin radius + this (x px_unit)
SUPPORT_SPAN_DEG = 60.0  # support hand: rim spots within +- this of its shoulder direction
SUPPORT_SPOTS = 7
SUPPORT_MOVE_S = 0.5  # minimum relocation time
SUPPORT_SPEED_PX_S = 600.0  # mean relocation speed along the rim (x px_unit)
SUPPORT_CLEARANCE = 1.2  # target spot must be this x min distance from the threading hand
SHADOW_BASE = 0.5  # shadow offset factor at height 0 (x shadow.offset), + height
SHADOW_BLUR_LIFT = 0.5  # blur grows by this fraction at height 1
SHADOW_BLUR_DOWNSCALE = 2  # the shadow is blurred at 1/2 resolution (speed)
LIGHT_STEP_DEG = 1.0  # relit sprites are cached per this much light azimuth (task 5.8)
LIT_CACHE = 128  # relit sprites kept (LRU; hand frames and arm levels)


def _tremor_wake(q: float) -> float:
    """Tremor scale rising from the steady wrap level to 1 over a phase progress q in [0, 1]."""
    q = min(max(q, 0.0), 1.0)
    return WRAP_NOISE_FACTOR + (1.0 - WRAP_NOISE_FACTOR) * q


def _tremor_settle(q: float) -> float:
    """Tremor scale falling from 1 to the steady wrap level over the first 30% of a wrap / knot."""
    q = min(max(q / 0.3, 0.0), 1.0)
    return 1.0 - (1.0 - WRAP_NOISE_FACTOR) * q


def _hermite(p0: float, v0: float, p1: float, v1: float, dur: float, t: float) -> tuple[float, float]:
    """Cubic Hermite position and velocity at t in [0, dur] (velocities in units per second)."""
    if dur <= 0:
        return p1, 0.0
    u = min(max(t / dur, 0.0), 1.0)
    m0, m1 = v0 * dur, v1 * dur
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    d00, d10, d01, d11 = 6 * u**2 - 6 * u, 3 * u**2 - 4 * u + 1, -6 * u**2 + 6 * u, 3 * u**2 - 2 * u
    pos = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    vel = (d00 * p0 + d10 * m0 + d01 * p1 + d11 * m1) / dur
    return pos, vel


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


@dataclass(frozen=True)
class HandState:
    """Planned hand state at one instant (before placement / filtering)."""

    xy: tuple[float, float]  # fingertip, frame px (tremor included)
    pose: str
    height: float  # 0 = on the board ... 1 = lifted
    phase: str  # "before" | "tug" | "carry" | "wrap" | "after"
    line: int  # line index the gesture belongs to (-1 before the first line)
    target_xy: tuple[float, float]  # pin being strung (for hand selection)
    prev_pose: str | None = None  # pose being faded out
    blend: float = 1.0  # weight of `pose` (1 - blend for prev_pose)
    angle_noise_deg: float = 0.0
    scale_mul: float = 1.0
    visible: bool = True  # False once the hand has left the frame (outro)


class LineGesture:
    """Tug -> carry -> wrap of one line a -> b (next pin c), timed by the timeline (docs/04 §5.1, §5.4).

    Wrap ends exactly at `t1` (the line's commit time). Velocity is continuous: zero at the tug ends
    (the hand stops where the motion reverses), and the carry flows into the wrap with matching speed
    and direction (the Bezier's end tangent is the arc's start tangent).
    """

    def __init__(
        self,
        start_xy: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray | None,
        center: np.ndarray,
        t0: float,
        t1: float,
        wrap_radius: float,
        px_unit: float,
        shares: tuple[float, float, float],
        bulge: float,
        intensity: float = 1.0,
        pause: float = 0.0,
        feed_xy: np.ndarray | None = None,
    ) -> None:
        """`pause`: share of the carry spent holding still first (micro pause); `feed_xy`: the carry
        first swings towards this point (the spool), as when pulling more thread."""
        self.t0, self.t1 = t0, t1
        self.intensity = float(np.clip(intensity, 0.0, 1.0))
        self.feeding = feed_xy is not None
        d = t1 - t0
        st, sc, _ = shares
        self.t_tug, self.t_carry = t0 + st * d, t0 + (st + sc) * d
        self.a, self.b = a, b
        self.start = np.asarray(start_xy, float)
        u_in = _unit(b - a)
        u_out = _unit(c - b) if c is not None else _unit(center - b)
        self.u_out = u_out
        # wrap: arc around b from direction u_in to u_out, around the outside of the V a-b-c
        r = wrap_radius
        th_in, th_out = np.arctan2(u_in[1], u_in[0]), np.arctan2(u_out[1], u_out[0])
        inner = _unit(-u_in + u_out) if c is not None else _unit(center - b)
        th_m = np.arctan2(inner[1], inner[0])
        ccw = (th_out - th_in) % (2 * np.pi)
        if (th_m - th_in) % (2 * np.pi) < ccw:  # the ccw sweep passes through the V: go the other way
            ccw -= 2 * np.pi
        if self.intensity < 1.0:  # faster lines: shorter wrap (down to ~90 deg), still ending at u_out
            full = abs(ccw)
            short = min(full, SHORT_WRAP_RAD)
            ccw = float(np.sign(ccw)) * (short + (full - short) * self.intensity)
            th_in = th_out - ccw
        self.r, self.th0, self.sweep = r, float(th_in), float(ccw)
        self.arc_len = abs(self.sweep) * r
        wrap_dur = max(t1 - self.t_carry, 1e-6)
        self.v_wrap = WRAP_ENTRY_SPEED * self.arc_len / wrap_dur
        # carry: cubic Bezier from the tug start to the arc start, end tangent = arc tangent
        p3 = b + r * np.array([np.cos(self.th0), np.sin(self.th0)])
        tan = np.sign(self.sweep) * np.array([-np.sin(self.th0), np.cos(self.th0)])
        p0 = self.start
        chord = float(np.hypot(*(p3 - p0)))
        side = _unit(np.array([-(p3 - p0)[1], (p3 - p0)[0]]))
        p1 = p0 + _unit(p3 - p0) * chord * CARRY_HANDLE + side * bulge * chord
        if feed_xy is not None:  # pull more thread: swing towards the spool before heading to b
            p1 = p0 + _unit(np.asarray(feed_xy, float) - p0) * FEED_PULL_PX * px_unit
        p2 = p3 - tan * chord * CARRY_HANDLE
        self.bez = np.array([p0, p1, p2, p3])
        us = np.linspace(0.0, 1.0, 65)
        pts = self._bezier(us)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        self.lut_u, self.lut_s = us, np.concatenate([[0.0], np.cumsum(seg)])
        self.carry_len = float(self.lut_s[-1])
        self.t_move = self.t_tug + float(np.clip(pause, 0.0, 0.5)) * (self.t_carry - self.t_tug)
        carry_dur = max(self.t_carry - self.t_move, 1e-6)
        self.v_wrap = min(self.v_wrap, 2.5 * self.carry_len / carry_dur)  # keeps the carry monotonic
        self.tug_dir = _unit(p1 - p0)
        self.tug_len = TUG_PX * px_unit

    def _bezier(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, float)[..., None]
        p0, p1, p2, p3 = self.bez
        return (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u**2 * p2 + u**3 * p3

    def phase(self, t: float) -> str:
        """tug | carry | wrap."""
        return "tug" if t < self.t_tug else ("carry" if t < self.t_carry else "wrap")

    def position(self, t: float) -> tuple[np.ndarray, float, float]:
        """(fingertip xy, height, phase progress 0..1) at time t in [t0, t1]."""
        if t < self.t_tug:
            q = (t - self.t0) / max(self.t_tug - self.t0, 1e-9)
            q2 = 1.0 - (1.0 - min(max(q, 0.0), 1.0)) ** TUG_EASE_POWER
            bump = float(np.sin(np.pi * q2)) ** 2
            return self.start + self.tug_dir * self.tug_len * bump, 0.15 * bump, q
        if t < self.t_move:  # micro pause: the hand rests a moment before the carry
            return self.start.copy(), 0.0, 0.0
        if t < self.t_carry:
            dur = self.t_carry - self.t_move
            s, _ = _hermite(0.0, 0.0, self.carry_len, self.v_wrap, dur, t - self.t_move)
            u = float(np.interp(s, self.lut_s, self.lut_u))
            q = (t - self.t_move) / max(dur, 1e-9)
            return self._bezier(u), float(np.sin(np.pi * q)) ** 0.7, q
        dur = self.t1 - self.t_carry
        w, _ = _hermite(0.0, self.v_wrap / max(self.arc_len, 1e-9), 1.0, 0.0, dur, t - self.t_carry)
        th = self.th0 + self.sweep * w
        q = (t - self.t_carry) / max(dur, 1e-9)
        return self.b + self.r * np.array([np.cos(th), np.sin(th)]), 0.0, q

    @property
    def end_xy(self) -> np.ndarray:
        """Fingertip when the line commits (end of the wrap)."""
        th = self.th0 + self.sweep
        return self.b + self.r * np.array([np.cos(th), np.sin(th)])


class HandMotion:
    """Planned fingertip path, height and pose over the whole video (pure function of time)."""

    def __init__(
        self,
        cfg: HandsConfig,
        geometry: SceneGeometry,
        sequence: np.ndarray,
        line_start: np.ndarray,
        line_end: np.ndarray,
        carry_pose_of: Callable[[tuple[float, float]], str] | None = None,
        noise: bool = True,
        intro_start: float = 0.0,
        outro_end: float | None = None,
        offstage_xy: tuple[float, float] | None = None,
        spool_xy: tuple[float, float] | None = None,
        rest_share: np.ndarray | None = None,
        sequences: dict[str, tuple[str, ...]] | None = None,
        clean_hold_s: float = CLEAN_HOLD_S,
    ) -> None:
        """`rest_share[k]`: share of line k spent resting (relaxed hand, still) before its gesture.
        `sequences`: finger frames of the wrap and tug phases (`HandSpriteSet.sequences`).
        With `offstage_xy` (a point outside the frame, towards the shoulder) the hand enters and ties a
        knot on the first pin during [intro_start, first line start], and after the last line ties off,
        cuts the thread and leaves the frame, keeping >= `clean_hold_s` clean before `outro_end`
        (CLEAN_HOLD_S at the end of the video, CHANGE_CLEAN_S before a thread change)."""
        self.cfg = cfg
        self.points = np.asarray(geometry.pins_xy, float)[np.asarray(sequence)]
        self.center = np.asarray(geometry.center, float)
        self.line_start = np.asarray(line_start, float)
        self.line_end = np.asarray(line_end, float)
        self.k = len(self.line_end)
        self.px_unit = geometry.outer_radius / PX_UNIT_RADIUS
        self.carry_pose_of = carry_pose_of or (lambda xy: "pinch")
        self.sequences = {**DEFAULT_SEQUENCES, **(sequences or {})}
        self.noise = noise
        rng = np.random.default_rng(cfg.seed)
        n = max(self.k, 1)
        ph = np.array([cfg.phases.tug, cfg.phases.carry, cfg.phases.wrap])
        jit = ph * (1 + rng.uniform(-PHASE_JITTER, PHASE_JITTER, size=(n, 3)))
        dur = (self.line_end - self.line_start) if self.k else np.ones(1)
        self.rest = (
            np.zeros(self.k) if rest_share is None else np.clip(np.asarray(rest_share, float), 0, 0.95)
        )
        if len(self.rest) != self.k:
            raise ValueError(f"rest_share has {len(self.rest)} entries for {self.k} lines")
        if self.k:
            dur = dur * (1.0 - self.rest)  # the gesture runs after the rest
        self.durations = dur
        self.intensity = np.clip((dur - FAST_LINE_S) / (FULL_GESTURE_S - FAST_LINE_S), 0.0, 1.0)
        jit[:, 0] *= self.intensity  # the tug fades out on faster lines
        self.shares = jit / jit.sum(axis=1, keepdims=True)
        bulge_scale = 0.5 + 0.5 * self.intensity
        self.bulge = rng.uniform(*CARRY_BULGE, size=n) * rng.choice([-1.0, 1.0], size=n) * bulge_scale
        self.wrap_r = cfg.wrap_radius_px * (1 + rng.uniform(-WRAP_RADIUS_JITTER, WRAP_RADIUS_JITTER, size=n))
        self._noise_phase = rng.uniform(0, 2 * np.pi, size=(4, len(NOISE_FREQS_HZ)))
        full = self.durations >= FULL_GESTURE_S
        self.pause = np.where(full & (rng.random(n) < MICRO_PAUSE_P), MICRO_PAUSE_SHARE, 0.0)
        self.spool = None if spool_xy is None else np.asarray(spool_xy, float)
        every = cfg.feed_every_lines
        idx = np.arange(n)
        self.feed = (every > 0) & (idx > 0) & (idx % max(every, 1) == 0) & full & (self.spool is not None)
        self._cache: dict[int, LineGesture] = {}
        self._poses: dict[int, str] = {}
        self.offstage = None if offstage_xy is None else np.asarray(offstage_xy, float)
        self.intro: tuple[float, float, float] | None = None  # t0, t_knot, t1
        if self.k and self.offstage is not None:
            t0, t1 = float(intro_start), float(self.line_start[0])
            if t1 - t0 >= MIN_CHOREO_S:
                self.intro = (t0, t0 + INTRO_ENTER_SHARE * (t1 - t0), t1)
        self.outro: tuple[float, float, float] | None = None  # t_end_lines, t_tied, t_gone
        if self.k and self.offstage is not None and outro_end is not None:
            t2 = float(self.line_end[-1])
            outro = float(outro_end) - t2
            avail = outro - clean_hold_s
            if avail < MIN_WITHDRAW_S:
                warnings.warn(
                    f"timing.outro_s is {outro:.2f}s: the hand needs >= {clean_hold_s + MIN_WITHDRAW_S:.1f}s "
                    f"to leave and keep {clean_hold_s:.1f}s of clean frames",
                    stacklevel=2,
                )
            tie = min(TIE_S, 0.4 * avail) if avail >= 0.5 else 0.0
            withdraw = float(np.clip(avail - tie, MIN_WITHDRAW_S, WITHDRAW_S))
            withdraw = min(withdraw, max(outro - tie - 1e-3, 1e-3))  # gone before the last frame
            self.outro = (t2, t2 + tie, t2 + tie + withdraw)

    def rest_xy(self) -> np.ndarray:
        """Fingertip before the first line: just outside the first pin, towards the second."""
        p0 = self.points[0]
        nxt = self.points[1] if len(self.points) > 1 else self.center
        return p0 + self.cfg.wrap_radius_px * _unit(nxt - p0)

    def gesture(self, k: int) -> LineGesture:
        """Gesture of line k (cached; built in order because each starts where the previous ended)."""
        if k in self._cache:
            return self._cache[k]
        done = [j for j in self._cache if j < k]
        for j in range(max(done) + 1 if done else 0, k):  # iterative: no deep recursion on long jumps
            self._build(j)
        return self._build(k)

    def _build(self, k: int) -> LineGesture:
        start = self.rest_xy() if k == 0 else self._cache[k - 1].end_xy
        a, b = self.points[k], self.points[k + 1]
        c = self.points[k + 2] if k + 2 < len(self.points) else None
        g = LineGesture(
            start,
            a,
            b,
            c,
            self.center,
            float(self.line_end[k] - self.durations[k]),
            float(self.line_end[k]),
            float(self.wrap_r[k]),
            self.px_unit,
            tuple(self.shares[k]),
            float(self.bulge[k]),
            float(self.intensity[k]),
            float(self.pause[k]),
            self.spool if self.feed[k] else None,
        )
        self._cache[k] = g
        if len(self._cache) > 64:  # keep memory bounded on long sequences
            for old in sorted(self._cache)[:16]:
                if old != k and old != k - 1:
                    del self._cache[old]
        return g

    # ------------------------------------------------------------ intro knot / outro tie-off (task 3.7)

    def _loop(self, pin: np.ndarray, r: float, th0: float, turns: float, q: float) -> np.ndarray:
        """Point on `turns` eased loops round `pin` starting (and ending) at angle th0."""
        th = th0 + 2 * np.pi * turns * ease_in_out(q)
        return pin + r * np.array([np.cos(th), np.sin(th)])

    def _intro_state(self, t: float) -> HandState:
        p0 = self.points[0]
        rest = self.rest_xy()
        if self.intro is None:
            return HandState(tuple(rest), "rest", 0.0, "before", -1, tuple(p0))
        t0, tk, t1 = self.intro
        if t < tk:  # bring the hand in from beyond the shoulder, lowering it onto the first pin
            u = ease_in_out((t - t0) / max(tk - t0, 1e-9))
            xy = self.offstage + (rest - self.offstage) * u
            return HandState(tuple(xy), "pinch", 0.7 * (1.0 - u), "enter", -1, tuple(p0))
        q = (t - tk) / max(t1 - tk, 1e-9)
        r = self.cfg.wrap_radius_px
        th0 = float(np.arctan2(rest[1] - p0[1], rest[0] - p0[0]))
        xy = self._loop(p0, r, th0, KNOT_LOOPS, q)
        prev, blend = None, 1.0
        if t - tk < POSE_CROSSFADE_S:
            prev, blend = "pinch", (t - tk) / POSE_CROSSFADE_S
        return HandState(tuple(xy), KNOT_POSE, 0.0, "knot", -1, tuple(p0), prev, blend)

    def _outro_state(self, t: float) -> HandState:
        g = self.gesture(self.k - 1)
        end = g.end_xy
        if self.outro is None:
            return HandState(tuple(end), "rest", 0.0, "after", self.k, tuple(g.b))
        t2, tt, tw = self.outro
        if t < tt:  # tie off: loops round the last pin
            th0 = float(np.arctan2(end[1] - g.b[1], end[0] - g.b[0]))
            xy = self._loop(g.b, g.r, th0, TIE_LOOPS, (t - t2) / max(tt - t2, 1e-9))
            return HandState(tuple(xy), KNOT_POSE, 0.0, "tie", self.k, tuple(g.b))
        if t < tw:  # thread cut: the hand lifts and leaves towards the shoulder
            u = ease_in_out((t - tt) / max(tw - tt, 1e-9))
            xy = end + (self.offstage - end) * u
            return HandState(tuple(xy), "pinch", 0.8 * u, "withdraw", self.k, tuple(g.b))
        return HandState(tuple(self.offstage), "pinch", 0.8, "gone", self.k, tuple(g.b), visible=False)

    def _with_tremor(self, st: HandState, t: float) -> HandState:
        """Same hand tremor as during the lines (steadier while looping round a pin)."""
        if not st.visible:
            return st
        nx, ny, rot, sc = self._noise(t)
        f = 1.0
        if st.phase == "knot" and self.intro is not None:
            f = _tremor_settle((t - self.intro[1]) / max(self.intro[2] - self.intro[1], 1e-9))
        elif st.phase == "tie":
            f = WRAP_NOISE_FACTOR
        elif st.phase == "withdraw" and self.outro is not None:
            f = _tremor_wake((t - self.outro[1]) / max(self.outro[2] - self.outro[1], 1e-9))
        xy = (st.xy[0] + f * nx, st.xy[1] + f * ny)
        return replace(st, xy=xy, angle_noise_deg=f * rot, scale_mul=sc)

    def exit_progress(self, t: float) -> float:
        """0 while the hand works, rising to 1 as it leaves the frame in the outro."""
        if self.outro is None:
            return 0.0
        _, tt, tw = self.outro
        return float(np.clip((t - tt) / max(tw - tt, 1e-9), 0.0, 1.0))

    def knot_pins(self, t: float) -> list[np.ndarray]:
        """Pins carrying a finished knot at time t (first pin after the intro, last after the tie-off)."""
        pins = []
        if self.intro is not None and t >= self.intro[2]:
            pins.append(self.points[0])
        if self.outro is not None and t >= self.outro[1]:
            pins.append(self.points[-1])
        return pins

    def clean_from(self) -> float | None:
        """Time from which the hand is gone (outro), if planned."""
        return None if self.outro is None else self.outro[2]

    def _carry_pose(self, k: int) -> str:
        if self.durations[k] < WRAP_POSES_S:
            return "pinch"
        if k not in self._poses:
            self._poses[k] = self.carry_pose_of(tuple(self.points[k + 1]))
        return self._poses[k]

    def _pose_at(self, k: int, g: LineGesture, t: float) -> tuple[str, float]:
        """Pose at t and the time that pose started (fewer pose changes on faster lines)."""
        d = self.durations[k]
        if d < WRAP_POSES_S:
            return "pinch", g.t0
        full = d >= FULL_GESTURE_S
        if t < g.t_tug:
            return self._tug_frame(g, t) if full else (self._carry_pose(k), g.t0)
        if t < g.t_carry:
            return self._carry_pose(k), (g.t_tug if full else g.t0)
        if not full:
            return "wrap_a", g.t_carry
        # the wrap steps through its finger frames in equal shares of the phase
        seq = self.sequences["wrap"]
        span = (g.t1 - g.t_carry) / len(seq)
        i = min(int((t - g.t_carry) / max(span, 1e-12)), len(seq) - 1)
        return seq[i], g.t_carry + i * span

    def _tug_frame(self, g: LineGesture, t: float) -> tuple[str, float]:
        """Tug frame following the pull (`LineGesture.position`'s bump): the wrist cocks back to the
        last frame at the peak and relaxes again; returns the frame and when it started."""
        seq = self.sequences["tug"]
        n = len(seq)
        if n == 1:
            return seq[0], g.t0
        dur = max(g.t_tug - g.t0, 1e-9)
        q = min(max((t - g.t0) / dur, 0.0), 1.0)
        q2 = 1.0 - (1.0 - q) ** TUG_EASE_POWER
        i = int(round(float(np.sin(np.pi * q2)) ** 2 * (n - 1)))
        if q2 <= 0.5 or i == n - 1:  # rising: frame i began where the bump crossed (i - 1/2) / (n - 1)
            q2s = float(np.arcsin(np.sqrt(np.clip((i - 0.5) / (n - 1), 0.0, 1.0)))) / np.pi if i else 0.0
        else:  # falling: where it dropped below (i + 1/2) / (n - 1)
            q2s = 1.0 - float(np.arcsin(np.sqrt(min((i + 0.5) / (n - 1), 1.0)))) / np.pi
        qs = 1.0 - (1.0 - q2s) ** (1.0 / TUG_EASE_POWER)
        return seq[i], g.t0 + qs * dur

    def line_at(self, t: float) -> int:
        """Line being strung at time t (-1 before the first, K after the last)."""
        if self.k == 0 or t < self.line_start[0]:
            return -1
        return int(np.searchsorted(self.line_end, t + 1e-9, side="right"))

    def _noise(self, t: float) -> tuple[float, float, float, float]:
        if not self.noise:
            return 0.0, 0.0, 0.0, 1.0
        w = np.array(NOISE_FREQS_HZ)
        s = np.sin(2 * np.pi * w * t + self._noise_phase) @ (np.array([1.0, 0.6, 0.35]) / 1.95)
        return (
            NOISE_PX * self.px_unit * s[0],
            NOISE_PX * self.px_unit * s[1],
            NOISE_ROT_DEG * s[2],
            1.0 + BREATH * s[3],
        )

    def state(self, t: float) -> HandState:
        """Hand state at time t (seconds)."""
        if self.k == 0 or t < self.line_start[0]:
            return self._with_tremor(self._intro_state(t), t)
        # same rule as timeline.committed: a line whose end time is reached is strung -> next gesture
        k = int(np.searchsorted(self.line_end, t + 1e-9, side="right"))
        if k >= self.k:
            return self._with_tremor(self._outro_state(t), t)
        g = self.gesture(k)
        if t < g.t0 and self.rest[k] > 0:  # tired hand resting before the gesture: relaxed, still
            nx, ny, rot, sc = self._noise(t)
            f = WRAP_NOISE_FACTOR
            xy = (float(g.start[0] + f * nx), float(g.start[1] + f * ny))
            return HandState(xy, "rest", REST_HEIGHT, "rest", k, tuple(g.b), None, 1.0, f * rot, sc)
        tt = min(max(t, g.t0), g.t1)
        xy, h, _ = g.position(tt)
        phase = g.phase(tt)
        pose, since = self._pose_at(k, g, tt)
        prev, blend = None, 1.0
        if tt - since < POSE_CROSSFADE_S:
            before = since - 1e-6
            if before >= g.t0:
                prev = self._pose_at(k, g, before)[0]
            elif self.rest[k] > 0:
                prev = "rest"
            elif k > 0:
                gp = self.gesture(k - 1)
                prev = self._pose_at(k - 1, gp, gp.t1 - 1e-6)[0]
            else:
                prev = KNOT_POSE if self.intro is not None else "rest"
            blend = (tt - since) / POSE_CROSSFADE_S
            if prev == pose:
                prev, blend = None, 1.0
        nx, ny, rot, sc = self._noise(t)
        # tremor scale eases between phases (steady while wrapping) so it never adds a jump
        if phase == "tug":
            f = _tremor_wake((tt - g.t0) / max(g.t_tug - g.t0, 1e-9))
        elif phase == "carry":
            f = (
                _tremor_wake((tt - g.t_tug) / max(0.3 * (g.t_carry - g.t_tug), 1e-9))
                if g.t_tug <= g.t0
                else 1.0
            )
        else:
            f = _tremor_settle((tt - g.t_carry) / max(g.t1 - g.t_carry, 1e-9))
        xy = (float(xy[0] + f * nx), float(xy[1] + f * ny))
        return HandState(xy, pose, h, phase, k, tuple(g.b), prev, blend, f * rot, sc)


class TimelapseClock:
    """Video time -> real (craftsman) time of a timelapse (docs/04 §5.5).

    Line k lasts d[k] s in the video and D[k] = max(real_seconds_per_line * pace[k], d[k]) s in real
    life; inside a line the mapping is linear. The intro, holds and the outro run at real speed (1:1)."""

    def __init__(self, line_start: np.ndarray, line_end: np.ndarray, real_durations: np.ndarray) -> None:
        self.s = np.asarray(line_start, float)
        self.e = np.asarray(line_end, float)
        k = len(self.e)
        self.d_video = self.e - self.s
        self.d_real = np.maximum(np.asarray(real_durations, float), self.d_video)
        gaps = np.zeros(k)  # holds between lines run 1:1
        if k > 1:
            gaps[1:] = self.s[1:] - self.e[:-1]
        before = np.concatenate([[0.0], np.cumsum(self.d_real)[:-1]]) if k else np.zeros(0)
        self.S = (self.s[0] if k else 0.0) + before + np.cumsum(gaps)
        self.E = self.S + self.d_real

    @property
    def real_start(self) -> np.ndarray:
        """Real start time of each line."""
        return self.S

    @property
    def real_end(self) -> np.ndarray:
        """Real end (commit) time of each line."""
        return self.E

    def __call__(self, t: float) -> float:
        """Real time at video time t (monotonic, continuous)."""
        if len(self.e) == 0 or t <= self.s[0]:
            return float(t)
        if t >= self.e[-1]:
            return float(self.E[-1] + (t - self.e[-1]))
        k = int(np.searchsorted(self.e, t, side="left"))
        if t == self.e[k]:
            return float(self.E[k])
        if t < self.s[k]:  # hold before line k
            return float(self.S[k] - (self.s[k] - t))
        return float(self.S[k] + (t - self.s[k]) / max(self.d_video[k], 1e-12) * self.d_real[k])


class HandAnimator:
    """HandMotion + HandRig + fast-speed behaviour: draws the craftsman hand frame by frame.

    Stateful (spring, speed weight, rotation filter): call `place` / `samples` with increasing t.
    `fast_mode: timelapse` (default): the motion is planned in real time (every line gets the full
    gesture, `real_seconds_per_line` x the fatigue pace) and each video frame samples it through a
    `TimelapseClock`, like a real timelapse: on fast lines the hand appears anywhere along its path,
    no rim glide, no motion blur (short shutter).
    Fast lines with `fast_mode: sweep | fade` (docs/04 §5.5): below FAST_BLEND_ON_S per line the
    planned gesture is blended into a critically damped spring that glides along the rim towards the
    pin being hooked (polar coordinates, nearest image of the target angle, time constant
    `spring_tau_s`); the blend weight is smoothed over SPEED_SMOOTH_S so an accelerating
    timeline never makes the hand jump.
    """

    def __init__(
        self,
        cfg: HandsConfig,
        geometry: SceneGeometry,
        frame_size: tuple[int, int],
        sequence: np.ndarray,
        line_start: np.ndarray,
        line_end: np.ndarray,
        sprites: HandSpriteSet | None = None,
        detail: float = 1.0,
        intro_start: float | None = None,
        outro_end: float | None = None,
        line_pace: np.ndarray | None = None,
        line_rest: np.ndarray | None = None,
        view: TiltView | None = None,
        clean_hold_s: float = CLEAN_HOLD_S,
    ) -> None:
        """With `intro_start` / `outro_end` (video times) the hand ties a knot on the first pin in the
        intro and ties off / leaves the frame in the outro (docs/04 §5.1). `line_pace` / `line_rest`
        (timeline fatigue) set the real length of each line and its rest share (timelapse).
        `clean_hold_s`: frames without the hand at the end of the outro (shorter for a thread change)."""
        self.cfg = cfg
        self.timelapse = cfg.fast_mode == "timelapse"
        line_start, line_end = np.asarray(line_start, float), np.asarray(line_end, float)
        k = len(line_end)
        pace = np.ones(k) if line_pace is None or len(line_pace) != k else np.asarray(line_pace, float)
        rest = None if line_rest is None or len(line_rest) != k else np.asarray(line_rest, float)
        self.clock: TimelapseClock | None = None
        if self.timelapse:
            self.clock = TimelapseClock(line_start, line_end, cfg.real_seconds_per_line * pace)
            to_real = self.clock
            line_start, line_end = self.clock.real_start, self.clock.real_end
            if outro_end is not None:
                outro_end = to_real(outro_end)
        self.rig = HandRig(cfg, geometry, frame_size, sprites=sprites, detail=detail, view=view)
        self.support = (
            SupportHand(cfg, geometry, frame_size, self.rig.sprites, detail, view)
            if cfg.support_hand
            else None
        )
        self._support_state: tuple[np.ndarray, float, HandPlacement, bool] | None = None

        def carry_pose(xy: tuple[float, float]) -> str:
            reach = self.rig.reach(self.rig.selector.side, xy)
            return "pinch_reach" if reach > REACH_POSE_AT else "pinch"

        side = self.rig.selector.side
        offstage = None
        self._offstage: dict[str, np.ndarray] = {}
        if intro_start is not None or outro_end is not None:
            self._offstage = {s: offstage_point(a, geometry) for s, a in cfg.shoulder_anchors.items()}
            offstage = tuple(self._offstage[side])
        self.motion = HandMotion(
            cfg,
            geometry,
            sequence,
            line_start,
            line_end,
            carry_pose,
            intro_start=0.0 if intro_start is None else intro_start,
            outro_end=outro_end,
            offstage_xy=offstage,
            spool_xy=cfg.spool_anchor,
            rest_share=rest,
            sequences=self.rig.sprites.sequences,
            clean_hold_s=clean_hold_s,
        )
        self.center = np.asarray(geometry.center, float)
        self.rim_radius = geometry.pin_circle_radius + cfg.wrap_radius_px
        self._t: float | None = None
        self._w = 0.0  # spring weight
        self._opacity = 1.0
        self._spring = np.zeros(4)  # theta, d theta, radius, d radius
        self._e_avg = 0.0  # smoothed angular offset to the target pins
        self._last_xy: np.ndarray | None = None
        self._travel = 0.0  # fingertip travel during the last frame (px), sets the blur samples

    # ------------------------------------------------------------ fast-speed behaviour

    def _line_seconds(self, t: float) -> float:
        """Shortest line duration over [t, t + SPEED_LOOKAHEAD_S]: the spring starts taking over
        before fast lines arrive (the blend weight is smoothed, so it must not lag the timeline).
        Infinite (no spring) outside the lines and when the outro choreography is that close."""
        m = self.motion
        if m.k == 0 or t < m.line_start[0]:
            return float("inf")
        if m.outro is not None and t + SPEED_LOOKAHEAD_S >= m.outro[0]:
            return float("inf")
        k0 = max(m.line_at(t), 0)
        k1 = int(np.searchsorted(m.line_start, t + SPEED_LOOKAHEAD_S, side="right"))
        if k0 >= m.k or k1 <= k0:
            return float("inf")
        return float(m.durations[k0:k1].min())

    def _spring_reset(self, xy: np.ndarray) -> None:
        self._e_avg = 0.0
        v = xy - self.center
        self._spring[:] = (np.arctan2(v[1], v[0]), 0.0, np.hypot(v[0], v[1]), 0.0)

    def _spring_step(self, target_xy: tuple[float, float], dt: float) -> np.ndarray:
        """Advance the critically damped polar spring by dt towards the pin; returns its xy."""
        th, om, r, vr = (float(v) for v in self._spring)
        tv = np.asarray(target_xy, float) - self.center
        e_inst = float(np.radians(wrap_deg(float(np.degrees(np.arctan2(tv[1], tv[0]) - th)))))
        # at hundreds of lines/s the target pins jump around the board: follow their smoothed offset
        # (nearest image of each target angle), not every single pin
        self._e_avg += (e_inst - self._e_avg) * (1.0 - float(np.exp(-dt / RIM_TARGET_SMOOTH_S)))
        tgt = th + self._e_avg
        w = 1.0 / self.cfg.spring_tau_s
        decay = float(np.exp(-w * dt))
        e = th - tgt
        th = tgt + (e + (om + w * e) * dt) * decay
        om = (om - w * (om + w * e) * dt) * decay
        om = float(np.clip(om, -RIM_MAX_RAD_S, RIM_MAX_RAD_S))
        th = float(np.clip(th, self._spring[0] - RIM_MAX_RAD_S * dt, self._spring[0] + RIM_MAX_RAD_S * dt))
        wr = 1.0 / RIM_RADIAL_TAU_S  # slower radial spring: the hand eases out to the rim
        dr = float(np.exp(-wr * dt))
        er = r - self.rim_radius
        r_new = self.rim_radius + (er + (vr + wr * er) * dt) * dr
        vr = (vr - wr * (vr + wr * er) * dt) * dr
        vmax = RIM_MAX_RAD_S * self.rim_radius
        vr = float(np.clip(vr, -vmax, vmax))
        r = float(np.clip(r_new, r - vmax * dt, r + vmax * dt))
        self._spring[:] = (th, om, r, vr)
        return self.center + r * np.array([np.cos(th), np.sin(th)])

    @property
    def fast_weight(self) -> float:
        """Current spring weight (0 = planned gesture, 1 = gliding along the rim)."""
        return self._w

    @property
    def opacity(self) -> float:
        """Hand opacity (fast_mode: fade)."""
        return self._opacity

    # ------------------------------------------------------------ placement

    def place(self, t: float) -> tuple[HandState, HandPlacement]:
        """State and placement at time t (advances the spring and the rotation filter)."""
        side_now = self.rig.selector.side
        if side_now in self._offstage:  # the hand leaves (and enters) towards its own shoulder
            self.motion.offstage = self._offstage[side_now]
        if self.clock is not None:
            return self._place_timelapse(t)
        st = self.motion.state(t)
        first = self._t is None
        dt = 0.0 if self._t is None else max(t - self._t, 0.0)
        self._t = t
        d = self._line_seconds(t) if st.phase in LINE_PHASES else float("inf")
        w_target = float(np.clip((FAST_BLEND_ON_S - d) / (FAST_BLEND_ON_S - FAST_LINE_S), 0.0, 1.0))
        # hand back to the planned choreography quickly when the intro/outro is next
        tau = SPEED_DROP_S if (w_target < self._w and not np.isfinite(d)) else SPEED_SMOOTH_S
        k_s = 1.0 if first else 1.0 - float(np.exp(-dt / tau))
        self._w += (w_target - self._w) * k_s
        o_target = 1.0
        if self.cfg.fast_mode == "fade" and np.isfinite(d):
            lps = 1.0 / max(d, 1e-9)
            o_target = 1.0 - float(np.clip((lps - FADE_LPS[0]) / (FADE_LPS[1] - FADE_LPS[0]), 0.0, 1.0))
        self._opacity += (o_target - self._opacity) * k_s
        g_xy = np.asarray(st.xy, float)
        if self._w < 1e-3 or first:  # the spring always starts from the planned position
            self._spring_reset(g_xy)
        if self._w < 1e-3:
            xy = g_xy
        else:
            s_xy = self._spring_step(st.target_xy, dt)
            ws = 1.0 - (1.0 - self._w) ** 3  # the gesture share vanishes quickly once lines get fast
            xy = (1.0 - ws) * g_xy + ws * s_xy
        self._last_xy = xy
        if self._w > 0.5 and st.phase in LINE_PHASES:
            st = replace(st, pose="pinch", prev_pose=None, blend=1.0, phase="fast")
        st = replace(
            st,
            xy=(float(xy[0]), float(xy[1])),
            height=(1.0 - self._w) * st.height + self._w * FAST_HEIGHT,
        )
        side = self.rig.selector.update(st.target_xy, allow_switch=st.phase == "wrap")
        pl = self.rig.place(
            st.xy,
            t,
            st.pose,
            st.height,
            side,
            angle_offset_deg=st.angle_noise_deg,
            scale_mul=st.scale_mul,
            blend_from=st.prev_pose,
            blend=st.blend,
        )
        return st, pl

    def real_time(self, t: float) -> float:
        """Motion time (real craftsman time in timelapse mode) at video time t."""
        return t if self.clock is None else self.clock(t)

    def _place_timelapse(self, t: float) -> tuple[HandState, HandPlacement]:
        """Timelapse: sample the real-time motion at the frame's real time (filters run in real time,
        so the arm follows the jumps of the sampled hand instead of lagging behind them)."""
        tr = self.clock(t)
        st = self.motion.state(tr)
        self._t = t
        self._last_xy = np.asarray(st.xy, float)
        side = self.rig.selector.update(st.target_xy, allow_switch=st.phase in ("wrap", "rest"))
        pl = self.rig.place(
            st.xy,
            tr,
            st.pose,
            st.height,
            side,
            angle_offset_deg=st.angle_noise_deg,
            scale_mul=st.scale_mul,
            blend_from=st.prev_pose,
            blend=st.blend,
        )
        return st, pl

    def knot_pins(self, t: float) -> list[np.ndarray]:
        """Pins carrying a finished knot at video time t."""
        return self.motion.knot_pins(self.real_time(t))

    def exit_progress(self, t: float) -> float:
        """0 while the hand works, rising to 1 as it leaves the frame (video time t)."""
        return self.motion.exit_progress(self.real_time(t))

    def samples(self, t: float, frame_dt: float) -> list[tuple[HandState, HandPlacement]]:
        """Motion-blur samples for the frame at t: N sub-frame placements spread over SHUTTER x frame_dt
        and ending exactly at t (the last one is the frame's state, used for the threads). N grows with
        the fingertip travel of the previous frame (one sample per BLUR_STEP_PX during the shutter),
        up to `motion_blur_samples`."""
        prev_xy = self._last_xy
        n = 1
        if self.clock is None and self.cfg.motion_blur_samples > 1 and frame_dt > 0 and self._t is not None:
            step = BLUR_STEP_PX * self.motion.px_unit
            n = int(np.clip(np.ceil(self._travel * SHUTTER / step), 1, self.cfg.motion_blur_samples))
        if n == 1 or self._t is None:
            out = [self.place(t)]
        else:
            t_prev = self._t
            times = [max(t - SHUTTER * frame_dt * (n - 1 - i) / n, t_prev + 1e-9) for i in range(n)]
            out = [self.place(ti) for ti in times]
        if prev_xy is not None:
            self._travel = float(np.hypot(*(np.asarray(out[-1][0].xy) - prev_xy)))
        if self.support is not None:
            self._support_state = self.support.update(self.real_time(t), out[-1][0].xy, self.exit_progress(t))
        return out

    # ------------------------------------------------------------ drawing

    def shadow_spec(
        self,
        height: float,
        camera: np.ndarray | None = None,
        zoom: float = 1.0,
        at: tuple[float, float] | None = None,
    ) -> ShadowSpec | None:
        """Drop shadow of the threading hand at `height` (see `shadow_for`)."""
        return shadow_for(self.cfg, height, camera, zoom, self._opacity, at)

    def _draw_support(self, frame: np.ndarray, camera: np.ndarray | None, zoom: float) -> None:
        if self.support is None or self._support_state is None:
            return
        _, h, pl, visible = self._support_state
        if visible:
            sh = shadow_for(self.cfg, h, camera, zoom, self._opacity, pl.fingertip)
            self.support.rig.draw(frame, [(pl, 1.0)], self._opacity, camera, zoom, sh)

    def render(
        self,
        frame: np.ndarray,
        st: HandState,
        pl: HandPlacement,
        camera: np.ndarray | None = None,
        zoom: float = 1.0,
    ) -> None:
        """Draw a placed hand (pose cross-fade, shadow) over `frame` (opaque uint8 RGBA, in place)."""
        self._draw_support(frame, camera, zoom)
        if not st.visible:
            return
        layers = [(pl, 1.0)]
        if st.prev_pose is not None and st.blend < 1.0:
            layers = [(self.rig.with_pose(pl, st.prev_pose), 1.0 - st.blend), (pl, st.blend)]
        sh = self.shadow_spec(st.height, camera, zoom, pl.fingertip)
        self.rig.draw(frame, layers, self._opacity, camera, zoom, sh)

    def render_image(
        self,
        frame: np.ndarray,
        st: HandState,
        image: np.ndarray | None,
        m: np.ndarray | None,
        camera: np.ndarray | None = None,
        zoom: float = 1.0,
    ) -> None:
        """Cinematic mode (task 5.11): draw a Blender-rendered hand frame (premultiplied RGBA, `m` 2x3
        image -> layout px) instead of the main hand's sprites; the support hand and the shadow as in
        `render`. `image` None: the main hand is out of view."""
        from stringart.render.cinematic import draw_image

        self._draw_support(frame, camera, zoom)
        if image is None or m is None or not st.visible:
            return
        mm = m if camera is None else compose_affine(camera, m)
        draw_image(frame, image, mm, self._opacity, self.shadow_spec(st.height, camera, zoom, st.xy))

    def render_samples(
        self,
        frame: np.ndarray,
        samples: list[tuple[HandState, HandPlacement]],
        camera: np.ndarray | None = None,
        zoom: float = 1.0,
    ) -> None:
        """Draw the motion-blurred hand: the sub-frame sprites averaged (one sample = plain render)."""
        if len(samples) == 1:
            self.render(frame, *samples[0], camera=camera, zoom=zoom)
            return
        self._draw_support(frame, camera, zoom)
        samples = [s for s in samples if s[0].visible]
        if not samples:
            return
        w = 1.0 / len(samples)
        st = samples[-1][0]
        self.rig.draw(
            frame,
            [(pl, w) for _, pl in samples],
            self._opacity,
            camera,
            zoom,
            self.shadow_spec(st.height, camera, zoom, samples[-1][1].fingertip),
        )

    def draw(self, frame: np.ndarray, t: float) -> tuple[HandState, HandPlacement]:
        """Place and draw the hand at time t over `frame` (opaque uint8 RGBA, in place)."""
        st, pl = self.place(t)
        self.render(frame, st, pl)
        return st, pl


# ===================================================================== intro/outro, support hand (task 3.7)


def offstage_point(shoulder: tuple[float, float], geometry: SceneGeometry) -> np.ndarray:
    """A fingertip position beyond the shoulder anchor, far enough that the hand is out of frame."""
    s = np.asarray(shoulder, float)
    return s + _unit(s - np.asarray(geometry.center, float)) * OFFSTAGE_EXTRA * 2 * geometry.outer_radius


def scene_light(cfg: HandsConfig, sprites: HandSpriteSet) -> tuple[float, float, float] | None:
    """Scene light in world px axes (towards the light): opposite the hand shadow offset, with the
    elevation of the sprite render's light. None when the set is not relightable or there is no
    shadow direction."""
    if sprites.shading is None:
        return None
    ox, oy = cfg.shadow.offset
    d = float(np.hypot(ox, oy))
    if d < 1e-9:
        return None
    lx, ly, lz = sprites.shading.light_dir
    r = float(np.hypot(lx, ly))
    return (-ox / d * r, -oy / d * r, float(lz))


def shadow_for(
    cfg: HandsConfig,
    height: float,
    camera: np.ndarray | None = None,
    zoom: float = 1.0,
    opacity: float = 1.0,
    at: tuple[float, float] | None = None,
) -> ShadowSpec | None:
    """Drop shadow for a hand at `height` (docs/04 §5.7): offset (0.5 + h) x shadow.offset in the light
    direction, blur (1 + 0.5 h) x shadow.blur_px, both carried through the camera. A 3x3 camera (tilted
    view) is linearized at the fingertip `at`."""
    sh = cfg.shadow
    if sh.opacity <= 0:
        return None
    h = float(np.clip(height, 0.0, 1.0))
    off = np.asarray(sh.offset, float) * (SHADOW_BASE + h)
    if camera is not None and camera.shape == (3, 3):
        camera = local_affine(camera, at if at is not None else (0.0, 0.0))
    if camera is not None:
        off = camera[:, :2] @ off
    sigma = sh.blur_px * (1.0 + SHADOW_BLUR_LIFT * h) * zoom / 2.0
    return ShadowSpec((float(off[0]), float(off[1])), float(sigma), sh.opacity * opacity)


def knot_ring(pin_xy: np.ndarray, pin_radius: float, px_unit: float = 1.0, segments: int = 16) -> np.ndarray:
    """Closed polyline of a few turns of thread hugging a pin (frame px)."""
    a = np.linspace(0.0, 2 * np.pi, segments + 1)[:, None]
    r = pin_radius + KNOT_RING_GAP_PX * px_unit
    return np.asarray(pin_xy, float) + r * np.hstack([np.cos(a), np.sin(a)])


class SupportHand:
    """Optional second (non-dominant) hand resting on the rim, holding the board (docs/04 §5.1).

    It sits on one of SUPPORT_SPOTS rim points within +-SUPPORT_SPAN_DEG of its own shoulder direction.
    When the threading hand comes closer than `support_min_dist_px`, it slides along the rim (eased,
    slightly lifted, >= SUPPORT_MOVE_S at ~SUPPORT_SPEED_PX_S) to the nearest spot at least
    SUPPORT_CLEARANCE x that distance away (the farthest spot if none is). It leaves with the
    threading hand and fades with it (fast_mode: fade). Not combinable with switch_hands.
    """

    def __init__(
        self,
        cfg: HandsConfig,
        geometry: SceneGeometry,
        frame_size: tuple[int, int],
        sprites: HandSpriteSet,
        detail: float = 1.0,
        view: TiltView | None = None,
    ) -> None:
        side = "left" if cfg.handedness == "right" else "right"
        if side not in cfg.shoulder_anchors:
            raise ValueError(f"hands.support_hand needs hands.shoulder_anchors.{side}")
        self.side = side
        sub = cfg.model_copy(update={"handedness": side, "switch_hands": False})
        self.rig = HandRig(sub, geometry, frame_size, sprites=sprites, detail=detail, view=view)
        c = np.asarray(geometry.center, float)
        shoulder = np.asarray(cfg.shoulder_anchors[side], float)
        base = np.arctan2(shoulder[1] - c[1], shoulder[0] - c[0])
        angs = base + np.radians(np.linspace(-SUPPORT_SPAN_DEG, SUPPORT_SPAN_DEG, SUPPORT_SPOTS))
        r = (geometry.rim_inner_radius + geometry.outer_radius) / 2.0
        self.spots = c + r * np.stack([np.cos(angs), np.sin(angs)], axis=1)
        self.angles, self.center, self.radius = angs, c, r
        self.idx = SUPPORT_SPOTS // 2
        self.min_dist = cfg.support_min_dist_px
        self.speed = SUPPORT_SPEED_PX_S * geometry.outer_radius / PX_UNIT_RADIUS
        self.offstage = offstage_point(tuple(shoulder), geometry)
        self._move: tuple[float, int, float, float] | None = None  # from angle, to spot, start, duration

    def update(
        self, t: float, working_xy: tuple[float, float], exit_u: float = 0.0
    ) -> tuple[np.ndarray, float, HandPlacement, bool]:
        """(fingertip, height, placement, visible) at time t (call with increasing t)."""
        w = np.asarray(working_xy, float)
        h = 0.0
        if self._move is not None:  # slide along the rim (arc), eased, slightly lifted
            a0, to, t0, dur = self._move
            q = (t - t0) / dur
            if q >= 1.0:
                self.idx, self._move = to, None
                xy = self.spots[to]
            else:
                a = a0 + (self.angles[to] - a0) * ease_in_out(q)
                xy = self.center + self.radius * np.array([np.cos(a), np.sin(a)])
                h = 0.6 * float(np.sin(np.pi * q))
        else:
            xy = self.spots[self.idx]
            if np.hypot(*(xy - w)) < self.min_dist:
                # nearest spot that is clear of the threading hand (else the farthest one)
                d = np.hypot(*(self.spots - w).T)
                order = np.argsort(np.abs(np.arange(SUPPORT_SPOTS) - self.idx), kind="stable")
                clear = [int(i) for i in order if d[i] >= SUPPORT_CLEARANCE * self.min_dist]
                to = clear[0] if clear else int(np.argmax(d))
                if to != self.idx:
                    arc = abs(self.angles[to] - self.angles[self.idx]) * self.radius
                    dur = max(SUPPORT_MOVE_S, arc / self.speed)
                    self._move = (float(self.angles[self.idx]), to, t, dur)
        if exit_u > 0:
            u = ease_in_out(exit_u)
            xy = xy + (self.offstage - xy) * u
            h = max(h, 0.8 * u)
        pl = self.rig.place((float(xy[0]), float(xy[1])), t, "rest", h)
        return xy, h, pl, exit_u < 1.0


# ============================================================================ free thread (task 3.4)

FREE_SAG = (0.03, 0.10)  # sideways sag of the free thread, fraction of its length: taut .. slack
FREE_OPACITY = 0.7  # relative to the thread alpha (the free end is a single loose strand)
FREE_SEGMENTS = 24


def free_thread_points(
    exit_xy: tuple[float, float],
    spool_xy: tuple[float, float],
    slack: float,
    side: float = 1.0,
    segments: int = FREE_SEGMENTS,
) -> np.ndarray:
    """Free thread from the hand (`thread_exit`) to the spool: a quadratic Bezier lying on the table,
    bowed sideways by FREE_SAG (slack 0 = taut ... 1 = loose); `side` = +-1 picks the bow side."""
    p0, p2 = np.asarray(exit_xy, float), np.asarray(spool_xy, float)
    d = p2 - p0
    length = float(np.hypot(*d))
    if length < 1e-9:
        return np.array([p0, p2])
    n = np.array([-d[1], d[0]]) / length
    sag = FREE_SAG[0] + (FREE_SAG[1] - FREE_SAG[0]) * float(np.clip(slack, 0.0, 1.0))
    p1 = (p0 + p2) / 2 + n * side * sag * length * 2.0  # control at 2x: curve apex = sag * length
    u = np.linspace(0.0, 1.0, segments + 1)[:, None]
    return np.ascontiguousarray((1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u**2 * p2)
