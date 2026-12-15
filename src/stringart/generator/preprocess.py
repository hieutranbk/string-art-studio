"""Crop, grayscale, CLAHE, gamma, linearization, circular mask, importance map.
Spec: docs/03 §2. Roadmap tasks 1.4, 1.8.

Pipeline (docs/03 §2): EXIF fix -> square crop -> resize R x R -> luma (sRGB domain) -> CLAHE ->
gamma -> linearize -> darkness d = 1 - B_lin (or B_lin when inverted) -> circular mask.
Contrast is adjusted perceptually (sRGB); the final target is linear to match the thread model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage import data as skdata
from skimage.feature import Cascade

from stringart.config import GeneratorConfig
from stringart.generator.darkness import hex_to_linear_rgb, linear_to_srgb, srgb_to_linear

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
LUMA_WEIGHTS = (0.299, 0.587, 0.114)
PIN_MARGIN_PX = 1.0
"""Must match geometry.pins.pin_positions_for_image(margin=...) so the mask equals the pin circle."""

CropBox = tuple[int, int, int]
"""(x, y, size) of the square crop in source image pixels."""
FaceBox = tuple[int, int, int, int]
"""(x, y, w, h) of a detected face on the R x R working grid."""

FACE_SIGMA_X = 0.5
FACE_SIGMA_Y = 0.6
"""Gaussian sigma of the face weight, as a fraction of the face box width / height."""
FACE_MIN_SIZE = 0.08
"""Smallest face side searched, as a fraction of R."""
FACE_CROP_CENTER_Y = 0.42
"""Auto face-crop: vertical position of the face center inside the square (0 = top)."""
FACE_DETECT_MAX_SIDE = 480
"""Auto face-crop: the source is downscaled to this longest side for detection."""
FACE_RETRY_SIDES = (FACE_DETECT_MAX_SIDE, 640)
"""Detection sizes tried in turn until a face is found (find_faces)."""
FACE_NMS_IOU = 0.3
"""Detections overlapping a larger one by more than this IoU are dropped."""
FACE_MIN_RELATIVE = 0.5
"""Faces smaller than this fraction of the largest face side are dropped (portrait use)."""
PORTRAIT_TOP_BIAS = 0.25
"""Auto face-crop without a face on a tall image: vertical offset fraction (0.5 = centered)."""
FACE_CONFIDENCE_LEVELS = (4, 8, 16)
"""min_neighbor_number thresholds; a face's confidence = the highest one it still passes."""

ALPHA_BACKGROUND = 0.5
"""Pixels with alpha below this are background (background-removed PNG)."""
TONE_FLOOR = 0.03
"""Tone weight: target brightness (linear) clamped to this before the power (caps the weight)."""

BG_TOLERANCE = 0.08
"""Background: max |brightness - background level| (sRGB, blurred) of a background pixel."""
BG_BLUR_SIGMA = 2.0
BG_MIN_FRACTION = 0.05
"""A background smaller than this fraction of the circle is ignored."""
BG_MAX_FRACTION = 0.9
"""...and so is one larger than this (no subject left: a flat image is not all background)."""
BG_LIGHT_RAMP = (0.55, 0.8)
"""Background level (sRGB brightness the thread must keep) where down-weighting starts / is full."""
BG_PROTECT_FRAC = 0.015
"""Band (fraction of R) along the subject's outline kept at full weight."""
BG_FEATHER_FRAC = 0.007
"""Gaussian feather (fraction of R) of the background weight edge."""


@dataclass(frozen=True)
class Target:
    """Optimization target on the R x R working grid (all arrays float32 / bool, shape (R, R))."""

    darkness: np.ndarray  # d in [0, 1], linear light, 0 outside the circle
    importance: np.ndarray  # w >= 0, 0 outside the circle
    mask: np.ndarray  # True inside the pin circle
    crop: CropBox
    faces: tuple[FaceBox, ...] = field(default=())
    background: np.ndarray | None = None  # bool (R, R): down-weighted light background, if any
    color: np.ndarray | None = None  # (R, R, 3) linear RGB, only with thread.colors (docs/03 §3.2)

    @property
    def resolution(self) -> int:
        """Side of the working grid."""
        return int(self.darkness.shape[0])


def load_image(path: Path) -> np.ndarray:
    """Read an image as uint8 RGB (H, W, 3), EXIF orientation applied, alpha composited on white."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def load_alpha(path: Path) -> np.ndarray | None:
    """Alpha channel as float32 [0, 1] (H, W), EXIF orientation applied; None without transparency.

    A background-removed PNG gives an exact subject mask (docs/03 §2): transparent = background.
    """
    with Image.open(Path(path)) as im:
        im = ImageOps.exif_transpose(im)
        if not (im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)):
            return None
        a = np.asarray(im.convert("RGBA"), dtype=np.uint8)[..., 3]
    if a.min() == 255:
        return None
    return (a.astype(np.float32) / 255.0).copy()


def square_crop_box(height: int, width: int, crop: CropBox | None = None) -> CropBox:
    """Validate a user crop, or return the centered largest square."""
    if crop is None:
        size = min(height, width)
        return ((width - size) // 2, (height - size) // 2, size)
    x, y, size = (int(v) for v in crop)
    if size <= 0 or x < 0 or y < 0 or x + size > width or y + size > height:
        raise ValueError(f"crop {crop} is outside the {width}x{height} image")
    return (x, y, size)


def crop_and_resize(rgb: np.ndarray, box: CropBox, resolution: int) -> np.ndarray:
    """Crop the square box and resize to resolution x resolution (area interpolation)."""
    x, y, size = box
    sq = rgb[y : y + size, x : x + size]
    interp = cv2.INTER_AREA if size >= resolution else cv2.INTER_CUBIC
    return cv2.resize(sq, (resolution, resolution), interpolation=interp)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Perceptual grayscale of sRGB-encoded uint8 RGB -> float32 in [0, 1] (still sRGB-encoded)."""
    r, g, b = LUMA_WEIGHTS
    f = rgb.astype(np.float32) / 255.0
    return np.clip(r * f[..., 0] + g * f[..., 1] + b * f[..., 2], 0.0, 1.0)


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    """CLAHE (clip 2.0, tiles 8x8) on a float [0, 1] image (8-bit internally)."""
    u8 = np.clip(np.rint(gray * 255.0), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(u8).astype(np.float32) / 255.0


def circle_mask(resolution: int, margin: float = PIN_MARGIN_PX) -> np.ndarray:
    """Boolean disk of radius R/2 - margin centered at ((R-1)/2, (R-1)/2) (same as the pin circle)."""
    c = (resolution - 1) / 2.0
    r = resolution / 2.0 - margin
    yy, xx = np.mgrid[0:resolution, 0:resolution]
    return (xx - c) ** 2 + (yy - c) ** 2 <= r * r


def processed_color(rgb_square: np.ndarray, cfg: GeneratorConfig) -> np.ndarray:
    """Linear RGB (R, R, 3) float32 with the same tone curve as `processed_brightness`: each pixel
    is scaled by processed / original luma, so CLAHE and gamma act on brightness and keep the hue."""
    gray = luma(rgb_square)
    ratio = processed_brightness(rgb_square, cfg) / np.maximum(gray, 1e-4)
    srgb = np.clip(rgb_square.astype(np.float32) / 255.0 * ratio[..., None], 0.0, 1.0)
    return srgb_to_linear(srgb)


def filter_target(target: Target, background: str) -> np.ndarray:
    """Target transmission (3, R, R) float32 of the colour-filter model (docs/03 §3.2): linear colour
    over the board colour, clipped to [0, 1] (threads cannot brighten the board), 1 outside the circle.
    Where the colour is less important (removed / light background) `target.importance` is low."""
    if target.color is None:
        raise ValueError("target has no colour: set thread.colors to preprocess for multicolor")
    t = target.color / np.maximum(hex_to_linear_rgb(background), 1e-6)
    t = np.where(target.mask[..., None], np.clip(t, 0.0, 1.0), 1.0)
    return np.ascontiguousarray(np.moveaxis(t, -1, 0), dtype=np.float32)


def processed_brightness(rgb_square: np.ndarray, cfg: GeneratorConfig) -> np.ndarray:
    """sRGB-encoded brightness in [0, 1] after CLAHE and gamma (before linearization)."""
    gray = luma(rgb_square)
    if cfg.preprocess.clahe:
        gray = apply_clahe(gray)
    if cfg.preprocess.gamma != 1.0:
        gray = np.power(gray, cfg.preprocess.gamma, dtype=np.float32)
    return gray.astype(np.float32)


@lru_cache(maxsize=1)
def _face_cascade() -> Cascade:
    return Cascade(skdata.lbp_frontal_face_cascade_filename())


def _cascade_boxes(img: np.ndarray, side: int, min_neighbors: int) -> list[FaceBox]:
    h, w = img.shape
    found = _face_cascade().detect_multi_scale(
        img=img,
        scale_factor=1.2,
        step_ratio=1,
        min_size=(side, side),
        max_size=(h, w),
        min_neighbor_number=min_neighbors,
    )
    return [(int(d["c"]), int(d["r"]), int(d["width"]), int(d["height"])) for d in found]


def detect_faces(gray: np.ndarray) -> tuple[FaceBox, ...]:
    """Frontal faces on a float [0, 1] grayscale image (LBP cascade bundled with scikit-image).

    Returns boxes after non-maximum suppression, most confident first (ties: largest first); faces
    much smaller than the largest one are dropped. With several faces, confidence = the highest
    neighbor threshold (FACE_CONFIDENCE_LEVELS) a face still passes, and faces below half the top
    confidence are dropped as false positives (clothing folds, hair). Deterministic.
    """
    h, w = gray.shape
    img = np.asarray(gray, dtype=np.float64)
    side = max(8, int(round(FACE_MIN_SIZE * min(h, w))))
    boxes = _cascade_boxes(img, side, FACE_CONFIDENCE_LEVELS[0])
    boxes.sort(key=lambda b: (-b[2] * b[3], b[0], b[1]))
    kept: list[FaceBox] = []
    for b in boxes:
        if kept and max(b[2], b[3]) < FACE_MIN_RELATIVE * max(kept[0][2], kept[0][3]):
            continue
        if all(_iou(b, k) <= FACE_NMS_IOU for k in kept):
            kept.append(b)
    if len(kept) < 2:
        return tuple(kept)
    conf = [FACE_CONFIDENCE_LEVELS[0]] * len(kept)
    for level in FACE_CONFIDENCE_LEVELS[1:]:
        strong = _cascade_boxes(img, side, level)
        hits = [i for i, b in enumerate(kept) if any(_iou(b, s) > FACE_NMS_IOU for s in strong)]
        if not hits:
            break
        for i in hits:
            conf[i] = level
    top = max(conf)
    # stable sort: `kept` is already ordered by area, then position
    order = sorted(range(len(kept)), key=lambda i: -conf[i])
    return tuple(kept[i] for i in order if 2 * conf[i] >= top)


def _iou(a: FaceBox, b: FaceBox) -> float:
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def face_weight_map(resolution: int, faces: tuple[FaceBox, ...]) -> np.ndarray:
    """max over faces of an axis-aligned Gaussian (peak 1) centered on each face box, float32 (R, R)."""
    yy, xx = np.mgrid[0:resolution, 0:resolution].astype(np.float32)
    g = np.zeros((resolution, resolution), dtype=np.float32)
    for x, y, w, h in faces:
        cx, cy = x + (w - 1) / 2.0, y + (h - 1) / 2.0
        sx, sy = max(FACE_SIGMA_X * w, 1.0), max(FACE_SIGMA_Y * h, 1.0)
        g = np.maximum(g, np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)))
    return g


def _on_black(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Undo the white composite of a cutout and put it on black (face detection retry)."""
    a = np.asarray(alpha, dtype=np.float32)[..., None]
    fg = rgb.astype(np.float32) - 255.0 * (1.0 - a)
    return np.clip(np.rint(fg), 0, 255).astype(np.uint8)


def find_faces(rgb: np.ndarray, alpha: np.ndarray | None = None) -> tuple[FaceBox, ...]:
    """Faces in source pixels, `detect_faces` on a downscaled copy, retried when nothing is found.

    The LBP cascade is brittle (a different resampling can lose a face), so failures are retried at
    each FACE_RETRY_SIDES and, for a cutout, also with the subject on black instead of white.
    """
    h, w = rgb.shape[:2]
    variants = [rgb] if alpha is None else [rgb, _on_black(rgb, alpha)]
    for max_side in FACE_RETRY_SIDES:
        k = min(1.0, max_side / max(h, w))
        for img in variants:
            small = (
                img
                if k == 1.0
                else cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            )
            faces = detect_faces(luma(small))
            if faces:
                return tuple(tuple(int(round(v / k)) for v in f) for f in faces)  # type: ignore[misc]
        if k == 1.0:
            break
    return ()


def face_crop_box(rgb: np.ndarray, scale: float, alpha: np.ndarray | None = None) -> CropBox:
    """Square crop around the most confident frontal face (head and shoulders).

    Side = scale * max(face w, h), the face center at FACE_CROP_CENTER_Y of the height; the box is
    shrunk to the image's shorter side and shifted to stay inside the image. Without a face: centered,
    except tall images which are biased upward (PORTRAIT_TOP_BIAS). `alpha`: cutout mask (retry).
    """
    h, w = rgb.shape[:2]
    faces = find_faces(rgb, alpha)
    if not faces:
        side = min(h, w)
        bias = PORTRAIT_TOP_BIAS if h > w else 0.5
        return (int((w - side) // 2), int(round((h - side) * bias)), side)
    fx, fy, fw, fh = faces[0]
    side = int(round(min(scale * max(fw, fh), h, w)))
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    x0 = int(round(min(max(cx - side / 2.0, 0), w - side)))
    y0 = int(round(min(max(cy - FACE_CROP_CENTER_Y * side, 0), h - side)))
    return (x0, y0, side)


def _faces_in_square(
    rgb: np.ndarray, square: np.ndarray, box: CropBox, resolution: int, alpha: np.ndarray | None
) -> tuple[FaceBox, ...]:
    """Faces on the working grid: the square itself, its black-backed cutout, then source faces
    (find_faces, with retries) mapped into the crop."""
    faces = detect_faces(luma(square))
    if faces:
        return faces
    if alpha is not None:
        a_sq = crop_and_resize(np.asarray(alpha, dtype=np.float32), box, resolution)
        faces = detect_faces(luma(_on_black(square, a_sq)))
        if faces:
            return faces
    x0, y0, size = box
    k = resolution / size
    mapped = []
    for fx, fy, fw, fh in find_faces(rgb, alpha):
        cx, cy = fx + fw / 2.0 - x0, fy + fh / 2.0 - y0
        if 0 <= cx < size and 0 <= cy < size:
            mapped.append(
                (int(round((fx - x0) * k)), int(round((fy - y0) * k)), int(round(fw * k)), int(round(fh * k)))
            )
    return tuple(mapped)


def background_mask(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Uniform background touching the pin circle's rim, and its brightness level.

    `gray` is sRGB brightness in [0, 1] (R, R). The level is the dominant brightness on the rim;
    background = pixels within BG_TOLERANCE of it (after a light blur) in components that touch the
    rim, morphologically opened. Returns an all-False mask when it covers less than BG_MIN_FRACTION
    or more than BG_MAX_FRACTION of the circle.
    """
    r = gray.shape[0]
    g = cv2.GaussianBlur(np.asarray(gray, dtype=np.float32), (0, 0), BG_BLUR_SIGMA)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rim = mask & ~inner
    vals = g[rim]
    if vals.size == 0:
        return np.zeros_like(mask), 0.0
    hist, edges = np.histogram(vals, bins=20, range=(0.0, 1.0))
    k = int(np.argmax(hist))
    near = vals[(vals >= edges[k] - BG_TOLERANCE) & (vals <= edges[k + 1] + BG_TOLERANCE)]
    level = float(np.median(near))
    cand = (np.abs(g - level) <= BG_TOLERANCE) & mask
    _, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    keep = np.unique(labels[rim & cand])
    bg = np.isin(labels, keep[keep > 0])
    ks = 2 * max(1, int(0.01 * r)) + 1
    bg = cv2.morphologyEx(bg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((ks, ks), np.uint8)).astype(bool)
    if not BG_MIN_FRACTION * mask.sum() <= bg.sum() <= BG_MAX_FRACTION * mask.sum():
        return np.zeros_like(mask), level
    return bg, level


def background_weight_map(
    bg: np.ndarray, level: float, weight: float, mask: np.ndarray | None = None
) -> np.ndarray:
    """Importance factor (R, R) float32: `weight` deep inside a light background, 1 elsewhere.

    Threads only darken, and every chord between two parts of the subject crosses the background:
    at full weight a light background dominates the error and starves the subject of lines. Dark
    backgrounds keep full weight (they are reachable); the factor ramps in with the level
    (BG_LIGHT_RAMP). A band along the subject's outline keeps full weight so the silhouette edge
    stays sharp; outside `mask` (the pin circle) counts as background, so the rim is not protected.
    """
    r = bg.shape[0]
    lo, hi = BG_LIGHT_RAMP
    light = float(np.clip((level - lo) / (hi - lo), 0.0, 1.0))
    if light == 0.0 or weight >= 1.0 or not bg.any():
        return np.ones(bg.shape, dtype=np.float32)
    band = 2 * max(1, int(round(BG_PROTECT_FRAC * r))) + 1
    region = bg if mask is None else bg | ~mask
    core = cv2.erode(region.astype(np.uint8), np.ones((band, band), np.uint8), borderValue=1)
    core = core.astype(np.float32)
    soft = cv2.GaussianBlur(core, (0, 0), max(BG_FEATHER_FRAC * r, 0.5))
    return (1.0 - (1.0 - weight) * light * soft).astype(np.float32)


def tone_weight_map(darkness: np.ndarray, mask: np.ndarray, exponent: float) -> np.ndarray:
    """max(1 - d, TONE_FLOOR)^-exponent inside the circle, normalized to mean 1 there (float32).

    The solver's squared error is in linear light, where a given perceived difference costs far
    more in light areas than in dark ones (exponent 1.17 = linearized sRGB error). A partial
    exponent shifts lines toward shadow detail without starving the highlights.
    """
    if exponent == 0.0 or not mask.any():
        return mask.astype(np.float32)
    b = np.maximum(1.0 - np.asarray(darkness, dtype=np.float64), TONE_FLOOR)
    tw = np.where(mask, b**-exponent, 0.0)
    return (tw / tw[mask].mean()).astype(np.float32)


def preprocess(
    image: Path | np.ndarray,
    cfg: GeneratorConfig,
    crop: CropBox | None = None,
    alpha: np.ndarray | None = None,
    with_color: bool | None = None,
) -> Target:
    """Build the optimization target from an image path or uint8 RGB array (docs/03 §2).

    `with_color` (default: when `thread.colors` is set) adds `Target.color` (docs/03 §3.2), e.g. to
    pick an automatic palette before any thread colour is chosen.

    `alpha` (float [0, 1], same H x W; read from the file when `image` is a path) marks a removed
    background: transparent pixels are the background, used instead of detecting one.
    """
    if cfg.preprocess.remove_background:
        raise ValueError("preprocess.remove_background is not implemented yet; set it to false")
    if isinstance(image, (str, Path)):
        rgb = load_image(image)
        if alpha is None:
            alpha = load_alpha(image)
    else:
        rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 RGB array (H, W, 3), got {rgb.dtype} {rgb.shape}")
    if alpha is not None and np.shape(alpha) != rgb.shape[:2]:
        raise ValueError(f"alpha shape {np.shape(alpha)} != image shape {rgb.shape[:2]}")

    if crop is None and cfg.preprocess.auto_crop == "face":
        crop = face_crop_box(rgb, cfg.preprocess.face_crop_scale, alpha)
    box = square_crop_box(rgb.shape[0], rgb.shape[1], crop)
    if alpha is not None and cfg.preprocess.alpha_background == "dark":
        rgb = _on_black(rgb, alpha)  # the removed background becomes a dark board area
    square = crop_and_resize(rgb, box, cfg.resolution)
    brightness_lin = srgb_to_linear(processed_brightness(square, cfg))
    darkness = brightness_lin if cfg.preprocess.invert else 1.0 - brightness_lin

    mask = circle_mask(cfg.resolution)
    darkness = np.where(mask, darkness, 0.0).astype(np.float32)
    faces: tuple[FaceBox, ...] = ()
    gray = luma(square)
    importance = mask.astype(np.float32)
    if cfg.preprocess.face_importance:
        faces = _faces_in_square(rgb, square, box, cfg.resolution, alpha)
        if faces:
            g = face_weight_map(cfg.resolution, faces)
            importance = np.where(mask, 1.0 + cfg.preprocess.importance_strength * g, 0.0).astype(np.float32)
    background = None
    weight = cfg.preprocess.background_weight if alpha is None else cfg.preprocess.cutout_background_weight()
    if weight < 1.0:
        if alpha is not None:
            # removed background: exact, and never worth threads whatever color it was composited on
            a_sq = crop_and_resize(np.asarray(alpha, dtype=np.float32), box, cfg.resolution)
            bg, level = (a_sq < ALPHA_BACKGROUND) & mask, 1.0
        else:
            # "light" = what the thread cannot restore: bright board for dark thread, inverted otherwise
            bg, level = background_mask(1.0 - gray if cfg.preprocess.invert else gray, mask)
        factor = background_weight_map(bg, level, weight, mask)
        if (factor < 1.0).any():
            background = bg
            importance = (importance * factor).astype(np.float32)
    if cfg.preprocess.tone_weight > 0.0:
        importance = importance * tone_weight_map(darkness, mask, cfg.preprocess.tone_weight)
    # multicolor shares the importance map above (faces, removed / light background, tone), so a
    # removed background may come out off-colour or uneven; only its target colour differs
    if with_color is None:
        with_color = bool(cfg.thread.colors)
    color = processed_color(square, cfg) if with_color else None
    return Target(
        darkness=darkness,
        importance=importance,
        mask=mask,
        crop=box,
        faces=faces,
        background=background,
        color=color,
    )


def target_preview(target: Target) -> np.ndarray:
    """uint8 grayscale image of the target as the finished art should look (sRGB-encoded)."""
    srgb = linear_to_srgb(1.0 - target.darkness)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def save_target_png(target: Target, path: Path) -> Path:
    """Write target_preview() to a PNG; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(target_preview(target), mode="L").save(path)
    return path
