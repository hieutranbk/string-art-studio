"""Static scene layers: table, board shadow, board, rim labels, pins.
Spec: docs/04 §2, §4. Roadmap task 2.2.

Layers 1-4 (table, board shadow, board face, rim + labels) are rendered once into an opaque RGBA
image `below`; layer 6 (nail heads, drawn ABOVE the thread layer) into a transparent premultiplied
RGBA image `pins`. Both are cached in memory per (scene config, pin count, numbering).

Geometry: `board.diameter_px` is the outer diameter including the rim; pins sit on a circle of radius
`rim inner radius - pins.inset_px`, numbered with geometry.pins (same convention as the generator).
The thread area diameter P (docs/04 §3.1) is the pin circle diameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import skia
from PIL import Image

from stringart.config import PinNumbering, SceneConfig
from stringart.generator.preprocess import PIN_MARGIN_PX
from stringart.geometry.pins import pin_angles, pin_positions, pin_positions_for_image

LABEL_FONT_FAMILIES = ("Bahnschrift", "Roboto Condensed", "Arial Narrow", "Arial", "DejaVu Sans")
NAIL_COLORS = {
    "brass_nail": ("#f6e4a8", "#c9a45c", "#7a5a22"),
    "silver_nail": ("#f6f6f6", "#b8bcc2", "#6c7077"),
}
RIM_EDGE_DARKEN = 0.85


# ---------------------------------------------------------------- helpers


def hex_rgb(color: str) -> tuple[int, int, int]:
    """'#rrggbb' -> (r, g, b) ints."""
    s = color.lstrip("#")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _skcolor(color: str, alpha: float = 1.0) -> int:
    r, g, b = hex_rgb(color)
    return skia.ColorSetARGB(int(round(alpha * 255)), r, g, b)


def _darken(color: str, k: float) -> str:
    r, g, b = (int(round(c * k)) for c in hex_rgb(color))
    return f"#{r:02x}{g:02x}{b:02x}"


def _surface(width: int, height: int) -> skia.Surface:
    info = skia.ImageInfo.Make(width, height, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    return skia.Surface.MakeRaster(info)


def _to_array(surface: skia.Surface) -> np.ndarray:
    # explicit premultiplied: toarray() defaults to unpremultiplied output
    img = surface.makeImageSnapshot()
    return np.ascontiguousarray(
        img.toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    )


def _from_array(rgba: np.ndarray) -> skia.Image:
    return skia.Image.fromarray(
        np.ascontiguousarray(rgba), colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType
    )


def alpha_over(dst: np.ndarray, src_premul: np.ndarray) -> np.ndarray:
    """Composite a premultiplied RGBA layer over an opaque RGBA image (numpy, uint8)."""
    a = src_premul[..., 3:4].astype(np.float32) / 255.0
    out = src_premul[..., :3].astype(np.float32) + dst[..., :3].astype(np.float32) * (1.0 - a)
    res = dst.copy()
    res[..., :3] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return res


# ---------------------------------------------------------------- geometry


@dataclass(frozen=True)
class SceneGeometry:
    """Board and pin placement in output pixels."""

    center: tuple[float, float]
    outer_radius: float
    rim_inner_radius: float
    pin_circle_radius: float
    pins_xy: np.ndarray  # (N, 2) float64, 0-based pin order
    angles: np.ndarray  # (N,) radians, math convention
    thread_box: tuple[int, int, int] | None = None  # (x0, y0, S): square thread layer, preview-aligned
    resolution: int | None = None  # generator R the box is aligned to

    @property
    def thread_diameter_px(self) -> float:
        """P in docs/04 §3.1: diameter of the pin circle."""
        return 2.0 * self.pin_circle_radius


PIN_GAP_SHARE = 0.38  # dense boards: nail head radius <= this x the pin spacing (heads never merge)
LABEL_MIN_ARC = 2.2  # rim labels at least this x label_size_px apart along the pin circle
LABEL_STEPS = (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000)


def pin_spacing(geo: SceneGeometry) -> float:
    """Distance between neighbouring pins along the pin circle (output px)."""
    return 2.0 * np.pi * geo.pin_circle_radius / max(len(geo.angles), 1)


def pin_radius(cfg: SceneConfig, geo: SceneGeometry) -> float:
    """Nail head radius drawn: `pins.radius_px`, shrunk on dense boards (600-2000 pins) so neighbouring
    heads stay apart (docs/04 §4)."""
    return float(min(cfg.pins.radius_px, PIN_GAP_SHARE * pin_spacing(geo)))


def label_every(cfg: SceneConfig, geo: SceneGeometry) -> int:
    """Rim label step: `pins.labels_every`, raised to the next round step (10, 20, 25, 50, ...) when
    the labels would overlap on a dense board (0 = no labels)."""
    every = cfg.pins.labels_every
    if every <= 0:
        return 0
    need = LABEL_MIN_ARC * cfg.pins.label_size_px / max(pin_spacing(geo), 1e-9)
    if every >= need:
        return every
    return next((s for s in LABEL_STEPS if s >= need and s >= every), int(np.ceil(need)))


def preview_box_size(pin_radius: float, resolution: int) -> int:
    """Side S of a generator preview whose pin circle (radius S/2 - S/R) is closest to `pin_radius`."""
    return max(4, int(round(2.0 * pin_radius / (1.0 - 2.0 * PIN_MARGIN_PX / resolution))))


def scene_geometry(
    cfg: SceneConfig, num_pins: int, numbering: PinNumbering, resolution: int | None = None
) -> SceneGeometry:
    """Board radii and pin coordinates for a scene.

    With `resolution` (the generator's R), the thread area is an integer-aligned S x S box and the pins
    are exactly where `export.render_preview(size=S)` puts them (shifted by the box origin), so the video
    thread layer reproduces the preview pixel for pixel (docs/04 §3.1). The board is centered on the box
    (shift < 0.5 px from `board.center`).
    """
    outer = cfg.board.diameter_px / 2.0
    rim_inner = outer - cfg.board.rim_width_px
    r_target = rim_inner - cfg.pins.inset_px
    ang = pin_angles(num_pins, numbering.start_angle_deg, numbering.direction)
    cx, cy = float(cfg.board.center[0]), float(cfg.board.center[1])
    if resolution is None:
        xy = pin_positions(num_pins, (cx, cy), r_target, numbering.start_angle_deg, numbering.direction)
        return SceneGeometry((cx, cy), outer, rim_inner, r_target, xy, ang)
    size = preview_box_size(r_target, resolution)
    x0 = int(round(cx - (size - 1) / 2.0))
    y0 = int(round(cy - (size - 1) / 2.0))
    margin = PIN_MARGIN_PX * (size / resolution)  # same expression as export.render_preview
    local = pin_positions_for_image(num_pins, size, numbering, margin=margin)
    xy = local + np.array([x0, y0], dtype=np.float64)
    center = (x0 + (size - 1) / 2.0, y0 + (size - 1) / 2.0)
    r_pins = size / 2.0 - margin
    return SceneGeometry(center, outer, rim_inner, r_pins, xy, ang, (x0, y0, size), int(resolution))


# ---------------------------------------------------------------- layer 1: table


def _smooth_noise(rng: np.random.Generator, coarse: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Upsampled gaussian noise, shape (size[1], size[0]) float32, ~unit std."""
    small = rng.standard_normal(coarse).astype(np.float32)
    return cv2.resize(small, size, interpolation=cv2.INTER_CUBIC)


@dataclass(frozen=True)
class WoodStyle:
    """Parameters of a procedural wood table (docs/04 §2 layer 1)."""

    base: str  # mean color
    grain_amp: float  # contrast of the main grain bands
    fine_amp: float  # contrast of fine grain lines
    streak_amp: float  # long low-contrast streaks along the grain
    period_px: float  # spacing of the main grain bands
    plank_px: float  # plank width
    plank_tone: float  # per-plank brightness variation (+/-)
    seam: float  # darkening at plank seams (0..1)
    knots_per_mpx: float  # knots per megapixel
    knot_dark: float  # darkening at a knot core (0..1)
    roughness: float = 0.0  # extra high-frequency grit (weathered wood)


WOOD_STYLES: dict[str, WoodStyle] = {
    # light oak, as in the reference video (docs/07)
    "light_oak": WoodStyle("#d9c6a5", 0.035, 0.018, 0.03, 31.0, 330.0, 0.045, 0.22, 0.3, 0.18),
    "whitewash": WoodStyle("#e2dbd0", 0.022, 0.012, 0.022, 36.0, 260.0, 0.03, 0.2, 0.2, 0.12),
    "honey_pine": WoodStyle("#d6a466", 0.06, 0.025, 0.04, 26.0, 300.0, 0.06, 0.25, 1.6, 0.35),
    "teak": WoodStyle("#a66d3f", 0.055, 0.03, 0.045, 22.0, 290.0, 0.05, 0.3, 0.4, 0.3),
    "walnut": WoodStyle("#6a4934", 0.07, 0.035, 0.05, 28.0, 280.0, 0.06, 0.35, 0.5, 0.35),
    "rustic_barn": WoodStyle(
        "#958671", 0.075, 0.04, 0.07, 24.0, 240.0, 0.09, 0.45, 1.0, 0.4, roughness=0.035
    ),
}


def procedural_wood(
    width: int,
    height: int,
    style: str | WoodStyle = "light_oak",
    seed: int = 7,
    grain: str = "vertical",
    base_color: str | None = None,
) -> np.ndarray:
    """Wood table with planks, grain, knots and specks, uint8 RGB (H, W, 3). Deterministic.

    `grain` 'vertical' runs planks and grain top-to-bottom, 'horizontal' left-to-right.
    `base_color` overrides the style's mean color.
    """
    if grain not in ("vertical", "horizontal"):
        raise ValueError(f"grain must be 'vertical' or 'horizontal', got {grain!r}")
    if grain == "horizontal":
        return np.ascontiguousarray(
            procedural_wood(height, width, style, seed, "vertical", base_color).transpose(1, 0, 2)
        )
    st = WOOD_STYLES[style] if isinstance(style, str) else style
    rng = np.random.default_rng(seed)
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)

    # grain coordinate u(x, y): x warped by smooth noise -> wavy bands running along y
    u = xs[None, :] + (
        _smooth_noise(rng, (6, 3), (width, height)) * 0.45 * st.period_px
        + _smooth_noise(rng, (40, 12), (width, height)) * 0.08 * st.period_px
    )
    n_knots = rng.poisson(st.knots_per_mpx * width * height / 1e6)
    knots = [(rng.uniform(0, width), rng.uniform(0, height), rng.uniform(5, 11)) for _ in range(n_knots)]
    for kx, ky, kr in knots:  # grain bends around knots
        x0, x1 = int(max(kx - 8 * kr, 0)), int(min(kx + 8 * kr, width))
        y0, y1 = int(max(ky - 14 * kr, 0)), int(min(ky + 14 * kr, height))
        dx = xs[None, x0:x1] - kx
        dy = ys[y0:y1, None] - ky
        u[y0:y1, x0:x1] += 2.2 * kr * np.sign(dx) * np.exp(-(dx**2) / (3 * kr) ** 2 - dy**2 / (6 * kr) ** 2)

    bands = np.sin(2 * np.pi * u / st.period_px)
    fine = np.sin(2 * np.pi * u / (st.period_px * 0.31) + 1.3)
    streaks = _smooth_noise(rng, (max(height // 60, 2), max(width // 3, 2)), (width, height))
    shade = 1.0 + st.grain_amp * bands + st.fine_amp * fine + st.streak_amp * streaks
    if st.roughness > 0:
        grit = cv2.GaussianBlur(rng.standard_normal((height, width)).astype(np.float32), (0, 0), 0.7)
        shade += st.roughness * grit * 0.6

    n_planks = max(1, round(width / st.plank_px))
    plank_w = width / n_planks
    edges = np.arange(1, n_planks) * plank_w + rng.uniform(-0.08, 0.08, size=n_planks - 1) * plank_w
    plank_id = np.searchsorted(edges, xs)
    tone = 1.0 + rng.uniform(-st.plank_tone, st.plank_tone, size=n_planks).astype(np.float32)
    shade *= tone[plank_id][None, :]
    for e in edges:  # dark seam with a soft edge
        d = np.abs(xs - e)
        shade *= (1.0 - st.seam * np.exp(-((d / 1.2) ** 2)))[None, :]

    for kx, ky, kr in knots:  # dark knot core, elongated along the grain
        x0, x1 = int(max(kx - 4 * kr, 0)), int(min(kx + 4 * kr, width))
        y0, y1 = int(max(ky - 6 * kr, 0)), int(min(ky + 6 * kr, height))
        dx = xs[None, x0:x1] - kx
        dy = ys[y0:y1, None] - ky
        shade[y0:y1, x0:x1] *= 1.0 - st.knot_dark * np.exp(-(dx**2) / kr**2 - dy**2 / (1.8 * kr) ** 2)

    base = np.array(hex_rgb(base_color or st.base), dtype=np.float32)
    rgb = base[None, None, :] * shade[..., None]
    for _ in range(int(width * height / 60000)):  # sparse small specks
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(0.8, 2.2)
        cv2.circle(
            rgb, (int(cx), int(cy)), int(round(r)), tuple(float(c) * 0.8 for c in base), -1, cv2.LINE_AA
        )
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _cover_resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(width / w, height / h)
    nw, nh = max(width, round(w * s)), max(height, round(h * s))
    res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x0, y0 = (nw - width) // 2, (nh - height) // 2
    return res[y0 : y0 + height, x0 : x0 + width]


def render_background(cfg: SceneConfig) -> np.ndarray:
    """Layer 1 as uint8 RGB (H, W, 3): solid color, texture file (cover-fit), or procedural wood
    (`wood_style`, used when `file` is unset or missing)."""
    w, h = cfg.output.width, cfg.output.height
    bg = cfg.background
    if bg.type == "solid":
        return np.broadcast_to(np.array(hex_rgb(bg.color), np.uint8), (h, w, 3)).copy()
    if bg.file is not None and Path(bg.file).is_file():
        with Image.open(bg.file) as im:
            return _cover_resize(np.asarray(im.convert("RGB")), w, h)
    return procedural_wood(w, h, bg.wood_style, bg.seed, bg.grain, bg.fallback_color)


# ---------------------------------------------------------------- layers 2-4: board


def _label_typeface(font: Path | None) -> skia.Typeface:
    if font is not None and Path(font).is_file():
        tf = skia.Typeface.MakeFromFile(str(font))
        if tf is not None:
            return tf
    style = skia.FontStyle(600, skia.FontStyle.kCondensed_Width, skia.FontStyle.kUpright_Slant)
    for fam in LABEL_FONT_FAMILIES:
        tf = skia.Typeface(fam, style)
        if tf is not None and tf.getFamilyName() == fam:
            return tf
    return skia.Typeface("", style)


def _visible_labels(
    cfg: SceneConfig, num_pins: int, first_index: int, every: int | None = None
) -> list[tuple[int, int, str]]:
    """(0-based index, label, color) for every label drawn on the rim (every `every` labels; default
    `pins.labels_every`) plus the highlighted ones."""
    every = cfg.pins.labels_every if every is None else every
    if every <= 0 and not cfg.pins.highlight:
        return []
    out = []
    for i in range(num_pins):
        label = i + first_index
        if label in cfg.pins.highlight:
            out.append((i, label, cfg.pins.highlight[label]))
        elif every > 0 and label % every == 0:
            out.append((i, label, cfg.pins.label_color))
    return out


def _draw_board(canvas: skia.Canvas, cfg: SceneConfig, geo: SceneGeometry, first_index: int) -> None:
    b = cfg.board
    cx, cy = geo.center
    if b.shadow and b.shadow_opacity > 0:
        p = skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(int(b.shadow_opacity * 255), 0, 0, 0))
        if b.shadow_blur_px > 0:
            p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, b.shadow_blur_px / 2.0))
        canvas.drawCircle(cx + b.shadow_offset_px[0], cy + b.shadow_offset_px[1], geo.outer_radius, p)

    canvas.drawCircle(cx, cy, geo.outer_radius, skia.Paint(AntiAlias=True, Color=_skcolor(b.rim_color)))
    canvas.drawCircle(cx, cy, geo.rim_inner_radius, skia.Paint(AntiAlias=True, Color=_skcolor(b.face_color)))
    if b.rim_width_px > 0:
        edge = skia.Paint(
            AntiAlias=True,
            Color=_skcolor(_darken(b.rim_color, RIM_EDGE_DARKEN)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=1.0,
        )
        canvas.drawCircle(cx, cy, geo.outer_radius - 0.5, edge)
        canvas.drawCircle(cx, cy, geo.rim_inner_radius, edge)

    labels = _visible_labels(cfg, len(geo.angles), first_index, label_every(cfg, geo))
    if not labels:
        return
    font = skia.Font(_label_typeface(cfg.pins.label_font), cfg.pins.label_size_px)
    font.setEdging(skia.Font.Edging.kAntiAlias)
    metrics = font.getMetrics()
    baseline = -(metrics.fAscent + metrics.fDescent) / 2.0  # vertically centered on the rim
    r_label = (geo.outer_radius + geo.rim_inner_radius) / 2.0
    for i, label, color in labels:
        theta = float(geo.angles[i])
        x = cx + r_label * math.cos(theta)
        y = cy - r_label * math.sin(theta)
        text = str(label)
        canvas.save()
        canvas.translate(x, y)
        # tangent text: "up" points away from the center; flipped on the lower half so it reads upright
        rot = 90.0 - math.degrees(theta)
        if math.sin(theta) < -1e-9:
            rot += 180.0
        canvas.rotate(rot)
        canvas.drawString(
            text,
            -font.measureText(text) / 2.0,
            baseline,
            font,
            skia.Paint(AntiAlias=True, Color=_skcolor(color)),
        )
        canvas.restore()


def _add_face_noise(rgba: np.ndarray, cfg: SceneConfig, geo: SceneGeometry) -> None:
    amp = cfg.board.face_noise
    if amp <= 0:
        return
    h, w = rgba.shape[:2]
    r = int(math.ceil(geo.rim_inner_radius)) + 1
    cx, cy = geo.center
    x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 1, w)
    y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 1, h)
    rng = np.random.default_rng(cfg.background.seed + 1)
    noise = rng.standard_normal((y1 - y0, x1 - x0)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.8) * 2.0 + 0.5 * _smooth_noise(
        rng, (12, 12), (x1 - x0, y1 - y0)
    )
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (geo.rim_inner_radius - 1.0) ** 2
    patch = rgba[y0:y1, x0:x1, :3].astype(np.float32)
    patch += (noise * amp * 255.0 * inside)[..., None]
    rgba[y0:y1, x0:x1, :3] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- layer 6: pins


def _draw_pins(canvas: skia.Canvas, cfg: SceneConfig, geo: SceneGeometry) -> None:
    r = pin_radius(cfg, geo)
    light, mid, dark = NAIL_COLORS[cfg.pins.style]
    shadow = skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(90, 0, 0, 0))
    shadow.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.6, r * 0.3)))
    rim = skia.Paint(
        AntiAlias=True,
        Color=_skcolor(dark, 0.8),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(0.6, r * 0.18),
    )
    for x, y in geo.pins_xy:
        canvas.drawCircle(x + 0.4 * r, y + 0.5 * r, r * 1.05, shadow)
        head = skia.Paint(AntiAlias=True)
        head.setShader(
            skia.GradientShader.MakeRadial(
                center=(x - 0.35 * r, y - 0.35 * r),
                radius=1.35 * r,
                colors=[_skcolor(light), _skcolor(mid), _skcolor(dark)],
                positions=[0.0, 0.45, 1.0],
            )
        )
        canvas.drawCircle(x, y, r, head)
        canvas.drawCircle(x, y, r - rim.getStrokeWidth() / 2.0, rim)


# ---------------------------------------------------------------- public API


@dataclass(frozen=True)
class StaticLayers:
    """Cached static layers for one scene + board."""

    below: np.ndarray  # (H, W, 4) uint8 RGBA, opaque: table, shadow, face, rim, labels
    pins: np.ndarray  # (H, W, 4) uint8 premultiplied RGBA: nail heads (drawn above the threads)
    geometry: SceneGeometry

    def below_image(self) -> skia.Image:
        """Layer 1-4 as a skia image."""
        return _from_array(self.below)

    def pins_image(self) -> skia.Image:
        """Layer 6 as a skia image (premultiplied)."""
        return _from_array(self.pins)

    def compose(self, thread_layer: np.ndarray | None = None) -> np.ndarray:
        """below + optional premultiplied thread layer + pins -> opaque RGBA (numpy, for stills/tests)."""
        out = self.below if thread_layer is None else alpha_over(self.below, thread_layer)
        return alpha_over(out, self.pins)


def render_static_layers(
    cfg: SceneConfig, num_pins: int, numbering: PinNumbering, resolution: int | None = None
) -> StaticLayers:
    """Render layers 1-4 and 6 (uncached). Pass the generator R to align pins with its preview."""
    w, h = cfg.output.width, cfg.output.height
    geo = scene_geometry(cfg, num_pins, numbering, resolution)

    surf = _surface(w, h)
    canvas = surf.getCanvas()
    bg = render_background(cfg)
    bg_rgba = np.dstack([bg, np.full(bg.shape[:2], 255, np.uint8)])
    canvas.drawImage(_from_array(bg_rgba), 0, 0)
    _draw_board(canvas, cfg, geo, numbering.first_index)
    below = _to_array(surf)
    _add_face_noise(below, cfg, geo)
    below[..., 3] = 255

    surf = _surface(w, h)
    surf.getCanvas().clear(skia.ColorTRANSPARENT)
    _draw_pins(surf.getCanvas(), cfg, geo)
    pins = _to_array(surf)
    below.setflags(write=False)
    pins.setflags(write=False)
    return StaticLayers(below=below, pins=pins, geometry=geo)


@lru_cache(maxsize=4)
def _cached(cfg_json: str, num_pins: int, numbering_json: str, resolution: int | None) -> StaticLayers:
    return render_static_layers(
        SceneConfig.model_validate_json(cfg_json),
        num_pins,
        PinNumbering.model_validate_json(numbering_json),
        resolution,
    )


def build_static_layers(
    cfg: SceneConfig, num_pins: int, numbering: PinNumbering, resolution: int | None = None
) -> StaticLayers:
    """Static layers, cached in memory per (scene config, pins, numbering, R). Arrays are read-only."""
    return _cached(
        cfg.model_dump_json(),
        int(num_pins),
        numbering.model_dump_json(),
        None if resolution is None else int(resolution),
    )
