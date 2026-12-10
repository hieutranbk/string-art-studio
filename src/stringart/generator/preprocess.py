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
from stringart.generator.darkness import linear_to_srgb, srgb_to_linear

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
FACE_NMS_IOU = 0.3
"""Detections overlapping a larger one by more than this IoU are dropped."""
FACE_MIN_RELATIVE = 0.5
"""Faces smaller than this fraction of the largest face side are dropped (portrait use)."""
PORTRAIT_TOP_BIAS = 0.25
"""Auto face-crop without a face on a tall image: vertical offset fraction (0.5 = centered)."""
"""Auto face-crop: the source is downscaled to this longest side for detection."""


@dataclass(frozen=True)
class Target:
    """Optimization target on the R x R working grid (all arrays float32 / bool, shape (R, R))."""

    darkness: np.ndarray  # d in [0, 1], linear light, 0 outside the circle
    importance: np.ndarray  # w >= 0, 0 outside the circle
    mask: np.ndarray  # True inside the pin circle
    crop: CropBox
    faces: tuple[FaceBox, ...] = field(default=())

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


def detect_faces(gray: np.ndarray) -> tuple[FaceBox, ...]:
    """Frontal faces on a float [0, 1] grayscale image (LBP cascade bundled with scikit-image).

    Returns boxes sorted by area (largest first) after non-maximum suppression; faces much smaller
    than the largest one are dropped. Deterministic.
    """
    h, w = gray.shape
    side = max(8, int(round(FACE_MIN_SIZE * min(h, w))))
    found = _face_cascade().detect_multi_scale(
        img=np.asarray(gray, dtype=np.float64),
        scale_factor=1.2,
        step_ratio=1,
        min_size=(side, side),
        max_size=(h, w),
    )
    boxes = [(int(d["c"]), int(d["r"]), int(d["width"]), int(d["height"])) for d in found]
    boxes.sort(key=lambda b: (-b[2] * b[3], b[0], b[1]))
    kept: list[FaceBox] = []
    for b in boxes:
        if kept and max(b[2], b[3]) < FACE_MIN_RELATIVE * max(kept[0][2], kept[0][3]):
            continue
        if all(_iou(b, k) <= FACE_NMS_IOU for k in kept):
            kept.append(b)
    return tuple(kept)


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


def face_crop_box(rgb: np.ndarray, scale: float) -> CropBox:
    """Square crop around the largest frontal face (head and shoulders).

    Side = scale * max(face w, h), the face center at FACE_CROP_CENTER_Y of the height; the box is
    shrunk to the image's shorter side and shifted to stay inside the image. Without a face: centered,
    except tall images which are biased upward (PORTRAIT_TOP_BIAS).
    """
    h, w = rgb.shape[:2]
    k = min(1.0, FACE_DETECT_MAX_SIDE / max(h, w))
    small = rgb if k == 1.0 else cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    faces = detect_faces(luma(small))
    if not faces:
        side = min(h, w)
        bias = PORTRAIT_TOP_BIAS if h > w else 0.5
        return (int((w - side) // 2), int(round((h - side) * bias)), side)
    fx, fy, fw, fh = (v / k for v in faces[0])
    side = int(round(min(scale * max(fw, fh), h, w)))
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    x0 = int(round(min(max(cx - side / 2.0, 0), w - side)))
    y0 = int(round(min(max(cy - FACE_CROP_CENTER_Y * side, 0), h - side)))
    return (x0, y0, side)


def preprocess(
    image: Path | np.ndarray,
    cfg: GeneratorConfig,
    crop: CropBox | None = None,
) -> Target:
    """Build the optimization target from an image path or uint8 RGB array (docs/03 §2)."""
    if cfg.preprocess.remove_background:
        raise ValueError("preprocess.remove_background is not implemented yet; set it to false")
    rgb = load_image(image) if isinstance(image, (str, Path)) else np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 RGB array (H, W, 3), got {rgb.dtype} {rgb.shape}")

    if crop is None and cfg.preprocess.auto_crop == "face":
        crop = face_crop_box(rgb, cfg.preprocess.face_crop_scale)
    box = square_crop_box(rgb.shape[0], rgb.shape[1], crop)
    square = crop_and_resize(rgb, box, cfg.resolution)
    brightness_lin = srgb_to_linear(processed_brightness(square, cfg))
    darkness = brightness_lin if cfg.preprocess.invert else 1.0 - brightness_lin

    mask = circle_mask(cfg.resolution)
    darkness = np.where(mask, darkness, 0.0).astype(np.float32)
    faces: tuple[FaceBox, ...] = ()
    importance = mask.astype(np.float32)
    if cfg.preprocess.face_importance:
        faces = detect_faces(luma(square))
        if faces:
            g = face_weight_map(cfg.resolution, faces)
            importance = np.where(mask, 1.0 + cfg.preprocess.importance_strength * g, 0.0).astype(np.float32)
    return Target(darkness=darkness, importance=importance, mask=mask, crop=box, faces=faces)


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
