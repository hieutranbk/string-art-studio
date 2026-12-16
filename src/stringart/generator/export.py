"""JSON / TXT / preview PNG / compare PNG / guide PDF (`guide.py`, task 4.2).
Spec: docs/02 §4, docs/03 §7. Roadmap tasks 1.6, 4.2, 5.15 (schema v2: multicolor threads + order).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from stringart.config import GeneratorConfig, PinNumbering
from stringart.generator.darkness import compose_rgb, render_brightness
from stringart.generator.greedy import GreedyResult, contact_radius
from stringart.generator.metrics import (
    ColorMetrics,
    Metrics,
    compute_color_metrics,
    compute_metrics,
    error_map,
    thread_length_m,
)
from stringart.generator.preprocess import PIN_MARGIN_PX, CropBox, Target, crop_and_resize, target_preview
from stringart.generator.v2 import V2Result
from stringart.geometry.pins import indices_to_labels, labels_to_indices, pin_positions_for_image

if TYPE_CHECKING:
    from stringart.generator.multicolor import MulticolorResult

FORMAT_NAME = "stringart-sequence"
FORMAT_VERSION = 1
"""Version written for monochrome results (v1 stays the monochrome format, docs/09 §E.5)."""
MULTICOLOR_FORMAT_VERSION = 2
ALGORITHM_VERSION = "1.0"
ALGORITHM_VERSIONS = {"greedy": ALGORITHM_VERSION, "linear": "2.0", "multicolor": "1.0"}
SolverResult = GreedyResult | V2Result
PREVIEW_SIZE = 2048
COMPARE_PANEL = 512


# ---------------------------------------------------------------- schema (docs/02 §4)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceImageInfo(_Model):
    file: str
    sha1: str | None = None
    crop: tuple[int, int, int] | None = None


class BoardInfo(_Model):
    shape: Literal["circle"] = "circle"
    diameter_mm: float = Field(gt=0)
    num_pins: int = Field(ge=3)
    pin_numbering: PinNumbering


class ThreadInfo(_Model):
    color: str | None = Field(None, pattern=r"^#[0-9a-fA-F]{6}$")  # v1 only (v2: `threads[].color`)
    width_mm: float = Field(gt=0)
    opacity: float = Field(gt=0, le=1)
    background: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")


class AlgorithmInfo(_Model):
    name: str
    version: str
    params: dict[str, Any]


class StatsInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    num_lines: int = Field(ge=0)
    thread_length_m: float = Field(ge=0)
    mse: float | None = None
    ssim: float | None = None
    elapsed_s: float = Field(ge=0)


class ThreadPath(_Model):
    """v2: one continuous thread of one colour; `sequence` holds pin labels (start pin included)."""

    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    name: str | None = None
    sequence: list[int]


class OrderPart(_Model):
    """v2: a part strung in one go: pins threads[thread].sequence[start .. end] (end - start lines).
    `thread` is the 0-based position in `threads`; start / end index that thread's sequence."""

    thread: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=1)


def _check_path(seq: list[int], n: int, first: int, what: str) -> None:
    if len(seq) < 1:
        raise ValueError(f"{what} must contain at least the start pin")
    bad = [p for p in seq if not first <= p < first + n]
    if bad:
        raise ValueError(f"{what}: pin labels out of range [{first}, {first + n - 1}]: {bad[:5]}")
    if any(a == b for a, b in zip(seq[:-1], seq[1:], strict=True)):
        raise ValueError(f"{what} contains a zero-length line (same pin twice in a row)")


class SequenceFile(_Model):
    """`*.stringart.json` (docs/02 §4). Pins are labels (first_index-based, default 1-based).

    v1 (monochrome): `thread.color` + `sequence`. v2 (multicolor, task 5.15): `threads` (one
    continuous path per colour) + `order` (parts in stringing order); no top-level `sequence`."""

    format: Literal["stringart-sequence"] = FORMAT_NAME
    version: Literal[1, 2] = FORMAT_VERSION
    created_at: datetime
    source_image: SourceImageInfo | None = None
    board: BoardInfo
    thread: ThreadInfo
    algorithm: AlgorithmInfo
    stats: StatsInfo
    sequence: list[int] | None = None
    threads: list[ThreadPath] | None = None
    order: list[OrderPart] | None = None

    @model_validator(mode="after")
    def _check_sequence(self) -> SequenceFile:
        n, first = self.board.num_pins, self.board.pin_numbering.first_index
        if self.version == 1:
            if self.threads is not None or self.order is not None:
                raise ValueError("version 1 has no 'threads' / 'order' (use version 2)")
            if self.sequence is None:
                raise ValueError("version 1 needs 'sequence'")
            if self.thread.color is None:
                raise ValueError("version 1 needs 'thread.color'")
            _check_path(self.sequence, n, first, "sequence")
            if len(self.sequence) - 1 != self.stats.num_lines:
                raise ValueError(
                    f"stats.num_lines={self.stats.num_lines} but sequence has {len(self.sequence) - 1}"
                )
            return self
        if self.sequence is not None:
            raise ValueError("version 2 has no top-level 'sequence' (paths are in 'threads')")
        if not self.threads or self.order is None:
            raise ValueError("version 2 needs 'threads' and 'order'")
        for i, t in enumerate(self.threads):
            _check_path(t.sequence, n, first, f"threads[{i}].sequence")
        total = sum(len(t.sequence) - 1 for t in self.threads)
        if total != self.stats.num_lines:
            raise ValueError(f"stats.num_lines={self.stats.num_lines} but threads have {total} lines")
        done = [0] * len(self.threads)  # next sequence position each thread must continue from
        for j, part in enumerate(self.order):
            if part.thread >= len(self.threads):
                raise ValueError(f"order[{j}].thread={part.thread} but there are {len(self.threads)} threads")
            if part.start != done[part.thread] or part.end <= part.start:
                raise ValueError(
                    f"order[{j}]: thread {part.thread} must continue at {done[part.thread]} "
                    f"with end > start, got [{part.start}, {part.end}]"
                )
            if part.end > len(self.threads[part.thread].sequence) - 1:
                raise ValueError(f"order[{j}].end={part.end} is past the end of thread {part.thread}")
            done[part.thread] = part.end
        missing = [i for i, t in enumerate(self.threads) if done[i] != len(t.sequence) - 1]
        if missing:
            raise ValueError(f"order does not cover every line of threads {missing}")
        return self

    @property
    def is_multicolor(self) -> bool:
        """True for a v2 (threads + order) document."""
        return self.version == 2

    def _to_indices(self, labels: list[int]) -> np.ndarray:
        return labels_to_indices(labels, self.board.num_pins, self.board.pin_numbering.first_index)

    def indices(self) -> np.ndarray:
        """0-based pin indices (int64) of the monochrome path (v1 only)."""
        if self.sequence is None:
            raise ValueError("multicolor (v2) document: use thread_indices() / parts()")
        return self._to_indices(self.sequence)

    def thread_indices(self) -> list[np.ndarray]:
        """0-based pin path of every thread (v1: one thread)."""
        if self.threads is None:
            return [self.indices()]
        return [self._to_indices(t.sequence) for t in self.threads]

    def thread_colors(self) -> list[str]:
        """Colour of every thread, aligned with `thread_indices()`."""
        if self.threads is None:
            return [str(self.thread.color)]
        return [t.color for t in self.threads]

    def parts(self) -> list[OrderPart]:
        """Stringing order (v1: the whole path as one part)."""
        if self.order is None:
            return (
                [OrderPart(thread=0, start=0, end=len(self.sequence or []) - 1)]
                if self.stats.num_lines
                else []
            )
        return list(self.order)


def load_sequence_file(path: Path) -> SequenceFile:
    """Read and validate a *.stringart.json file."""
    return SequenceFile.model_validate_json(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- builders


def file_sha1(path: Path) -> str:
    """SHA-1 hex digest of a file."""
    h = hashlib.sha1()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sequence_file(
    cfg: GeneratorConfig,
    result: SolverResult,
    metrics: Metrics | None = None,
    source_image: Path | None = None,
    crop: CropBox | None = None,
) -> SequenceFile:
    """Assemble the JSON document for a solver result (sequence converted to labels)."""
    numbering = cfg.board.pin_numbering
    params = _base_params(cfg)
    if cfg.algorithm == "linear":
        params["linear"] = cfg.linear.model_dump()
    if cfg.algorithm == "linear" or cfg.refine.after_greedy:
        params["refine"] = cfg.refine.model_dump()
    stats = StatsInfo(
        num_lines=result.num_lines,
        thread_length_m=round(
            thread_length_m(result.sequence, cfg.num_pins, cfg.board.diameter_mm, cfg.board.pin_diameter_mm),
            2,
        ),
        mse=None if metrics is None else round(metrics.mse, 6),
        ssim=None if metrics is None else round(metrics.ssim, 4),
        elapsed_s=round(result.elapsed_s, 3),
        stop_reason=result.stop_reason,
        **(
            {} if metrics is None or metrics.face_ssim is None else {"face_ssim": round(metrics.face_ssim, 4)}
        ),
        **getattr(result, "extra_stats", {}),
    )
    return SequenceFile(
        created_at=datetime.now().astimezone().replace(microsecond=0),
        source_image=_source_info(source_image, crop),
        board=BoardInfo(diameter_mm=cfg.board.diameter_mm, num_pins=cfg.num_pins, pin_numbering=numbering),
        thread=ThreadInfo(
            color=cfg.thread.color,
            width_mm=cfg.thread.width_mm,
            opacity=round(cfg.thread_opacity, 6),
            background=cfg.thread.background,
        ),
        algorithm=AlgorithmInfo(
            name=cfg.algorithm,
            version=ALGORITHM_VERSIONS.get(cfg.algorithm, ALGORITHM_VERSION),
            params=params,
        ),
        stats=stats,
        sequence=indices_to_labels(result.sequence, cfg.num_pins, numbering.first_index),
    )


def _source_info(source_image: Path | None, crop: CropBox | None) -> SourceImageInfo | None:
    if source_image is None:
        return None
    p = Path(source_image)
    return SourceImageInfo(file=p.name, sha1=file_sha1(p) if p.is_file() else None, crop=crop)


def _base_params(cfg: GeneratorConfig) -> dict[str, Any]:
    return {
        "max_lines": cfg.max_lines,
        "line_weight": cfg.line_weight,
        "min_distance": cfg.min_distance,
        "resolution": cfg.resolution,
        "random_sample": cfg.random_sample,
        "seed": cfg.seed,
        "recent_pins_window": cfg.recent_pins_window,
        "score_mode": cfg.score_mode,
        "two_phase_split": cfg.two_phase_split,
        "face_importance": cfg.preprocess.face_importance,
        "importance_strength": cfg.preprocess.importance_strength,
        "background_weight": cfg.preprocess.background_weight,
        "alpha_background": cfg.preprocess.alpha_background,
        "alpha_background_weight": cfg.preprocess.cutout_background_weight(),
        "tone_weight": cfg.preprocess.tone_weight,
        "start_pin": cfg.start_pin,
        "pin_contact": cfg.pin_contact,
    }


def thread_name(color: str) -> str | None:
    """Name of a palette thread colour (`palette.THREAD_COLORS`), None for a custom colour."""
    from stringart.generator.palette import THREAD_COLORS

    return next((n for n, h in THREAD_COLORS.items() if h == color.lower()), None)


def build_multicolor_file(
    cfg: GeneratorConfig,
    result: MulticolorResult,
    metrics: ColorMetrics | None = None,
    source_image: Path | None = None,
    crop: CropBox | None = None,
) -> SequenceFile:
    """Schema v2 document of a multicolor result: one thread per colour that has lines, `order`
    from `multicolor.stringing_order` (cfg.multicolor)."""
    from stringart.generator.multicolor import stringing_order

    numbering = cfg.board.pin_numbering
    keep = [k for k, seq in enumerate(result.sequences) if len(seq) > 1]
    colors = [result.colors[k] for k in keep]
    seqs = [result.sequences[k] for k in keep]
    parts = stringing_order(
        colors, [len(q) - 1 for q in seqs], cfg.multicolor.parts, cfg.multicolor.min_part_lines
    )
    params = _base_params(cfg) | {
        "colors": list(result.colors),
        "parts": cfg.multicolor.parts,
        "min_part_lines": cfg.multicolor.min_part_lines,
    }
    length = sum(
        thread_length_m(q, cfg.num_pins, cfg.board.diameter_mm, cfg.board.pin_diameter_mm) for q in seqs
    )
    extra: dict[str, Any] = {"lines_per_thread": [len(q) - 1 for q in seqs]}
    if metrics is not None:
        extra |= {"delta_e": round(metrics.delta_e, 3), "ssim_l": round(metrics.ssim_l, 4)}
        if metrics.face_ssim_l is not None:
            extra["face_ssim_l"] = round(metrics.face_ssim_l, 4)
    return SequenceFile(
        version=MULTICOLOR_FORMAT_VERSION,
        created_at=datetime.now().astimezone().replace(microsecond=0),
        source_image=_source_info(source_image, crop),
        board=BoardInfo(diameter_mm=cfg.board.diameter_mm, num_pins=cfg.num_pins, pin_numbering=numbering),
        thread=ThreadInfo(
            width_mm=cfg.thread.width_mm,
            opacity=round(cfg.thread_opacity, 6),
            background=cfg.thread.background,
        ),
        algorithm=AlgorithmInfo(name="multicolor", version=ALGORITHM_VERSIONS["multicolor"], params=params),
        stats=StatsInfo(
            num_lines=sum(len(q) - 1 for q in seqs),
            thread_length_m=round(length, 2),
            elapsed_s=round(result.elapsed_s, 3),
            stop_reason=result.stop_reason,
            **extra,
        ),
        threads=[
            ThreadPath(
                color=c,
                name=thread_name(c),
                sequence=indices_to_labels(q, cfg.num_pins, numbering.first_index),
            )
            for c, q in zip(colors, seqs, strict=True)
        ],
        order=[OrderPart(thread=k, start=a, end=b) for k, a, b in parts],
    )


def render_preview(
    sequence: list[int] | np.ndarray,
    num_pins: int,
    numbering: PinNumbering,
    opacity: float,
    resolution: int,
    thread_color: str,
    background: str,
    size: int = PREVIEW_SIZE,
    pin_radius: float = 0.0,
) -> np.ndarray:
    """Render a 0-based sequence at `size` px with the shared darkness model -> uint8 RGB (size, size, 3).

    Geometry is the working grid scaled by s = size/R. alpha is the thread width in pixel units
    (docs/03 §3), so it scales by s too; coverage stays ~1 px wide, hence the same physical
    darkness at any output size. Valid while alpha * s <= 1 (thread not wider than a pixel).
    `pin_radius` (working-grid px, `greedy.contact_radius`): lines touch the nail flanks (docs/03 §3.1).
    """
    scale = size / resolution
    xy = pin_positions_for_image(num_pins, size, numbering, margin=PIN_MARGIN_PX * scale)
    b = render_brightness(xy, sequence, size, opacity * scale, pin_radius * scale)
    return compose_rgb(b, thread_color, background)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 0, 0), 2, cv2.LINE_AA)
    return out


def compare_image(
    target: Target,
    brightness: np.ndarray,
    cfg: GeneratorConfig,
    original_rgb: np.ndarray | None = None,
    panel: int = COMPARE_PANEL,
) -> np.ndarray:
    """4 panels: original crop | preprocessed target | result | error map -> uint8 RGB."""

    def fit(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        return cv2.resize(img, (panel, panel), interpolation=cv2.INTER_AREA)

    if original_rgb is not None:
        orig = crop_and_resize(original_rgb, target.crop, panel)
    else:
        orig = np.full((panel, panel, 3), 128, dtype=np.uint8)
    result = compose_rgb(np.asarray(brightness).reshape(target.darkness.shape), "#000000", "#ffffff")
    err = error_map(target, brightness)
    err_u8 = np.clip(np.rint(err / max(float(err.max()), 1e-6) * 255.0), 0, 255).astype(np.uint8)
    err_rgb = cv2.cvtColor(cv2.applyColorMap(err_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    err_rgb[~target.mask] = 0
    panels = [
        _label(fit(orig), "original"),
        _label(fit(target_preview(target)), "target"),
        _label(fit(result), f"result ({cfg.num_pins} pins)"),
        _label(fit(err_rgb), f"error (max {float(err.max()):.2f})"),
    ]
    return np.hstack(panels)


# ---------------------------------------------------------------- writers


@dataclass(frozen=True)
class ExportPaths:
    """Files written by `export_all`."""

    json: Path
    txt: Path
    preview: Path
    compare: Path
    guide: Path


def write_sequence_json(doc: SequenceFile, path: Path) -> Path:
    """Write a validated document as pretty JSON (every pin path on one line).

    v1 keeps its exact layout (no `threads` / `order` keys); v2 has no top-level `sequence`."""
    data = json.loads(doc.model_dump_json())
    for key in ("sequence", "threads", "order"):
        if data.get(key) is None:
            data.pop(key, None)
    paths: list[list[int]] = []

    def stash(seq: list[int]) -> str:
        paths.append(seq)
        return f"@@path{len(paths) - 1}@@"

    if "sequence" in data:
        data["sequence"] = stash(data["sequence"])
    for t in data.get("threads", []):
        t["sequence"] = stash(t["sequence"])
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if "order" in data:  # one part per line
        body = ",\n".join("    " + json.dumps(o) for o in data["order"])
        start = text.index('"order": [')
        end = text.index("]", start)
        text = text[:start] + '"order": [\n' + body + "\n  " + text[end:]
    for i, seq in enumerate(paths):
        text = text.replace(f'"@@path{i}@@"', json.dumps(seq))
    text += "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def sequence_txt(doc: SequenceFile) -> str:
    """TXT text: v1 one pin label per line; v2 the parts in stringing order, each headed by a '#'
    comment line saying which thread to tie on (docs/03 §7)."""
    if not doc.is_multicolor:
        return "\n".join(str(p) for p in doc.sequence or []) + "\n"
    threads, order = doc.threads or [], doc.order or []
    lines = [
        f"# stringart-sequence v2: {len(threads)} threads, {len(order)} parts, {doc.stats.num_lines} lines"
    ]
    for i, t in enumerate(threads, 1):
        lines.append(f"# thread {i}: {t.name or t.color} {t.color} ({len(t.sequence) - 1} lines)")
    for j, part in enumerate(order, 1):
        t = threads[part.thread]
        total = len(t.sequence) - 1
        lines.append(
            f"# part {j}/{len(order)}: thread {part.thread + 1} {t.name or t.color} {t.color}, "
            f"lines {part.start + 1}-{part.end} of {total}, from pin {t.sequence[part.start]}"
        )
        lines.extend(str(p) for p in t.sequence[part.start : part.end + 1])
    return "\n".join(lines) + "\n"


def write_sequence_txt(doc: SequenceFile, path: Path) -> Path:
    """Write `sequence_txt(doc)` (docs/03 §7)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sequence_txt(doc), encoding="utf-8")
    return path


def _save_rgb(img: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(path)
    return path


def export_all(
    out_dir: Path,
    name: str,
    cfg: GeneratorConfig,
    target: Target,
    result: SolverResult,
    source_image: Path | None = None,
    original_rgb: np.ndarray | None = None,
    preview_size: int = PREVIEW_SIZE,
) -> ExportPaths:
    """Compute metrics and write name.stringart.json / .sequence.txt / .preview.png / .compare.png /
    .guide.pdf."""
    from stringart.generator.guide import write_guide_pdf

    out_dir = Path(out_dir)
    metrics = compute_metrics(target, result.brightness)
    doc = build_sequence_file(cfg, result, metrics, source_image, target.crop)
    preview = render_preview(
        result.sequence,
        cfg.num_pins,
        cfg.board.pin_numbering,
        cfg.thread_opacity,
        cfg.resolution,
        cfg.thread.color,
        cfg.thread.background,
        preview_size,
        contact_radius(cfg),
    )
    preview_png = _save_rgb(preview, out_dir / f"{name}.preview.png")
    return ExportPaths(
        json=write_sequence_json(doc, out_dir / f"{name}.stringart.json"),
        txt=write_sequence_txt(doc, out_dir / f"{name}.sequence.txt"),
        preview=preview_png,
        compare=_save_rgb(
            compare_image(target, result.brightness, cfg, original_rgb), out_dir / f"{name}.compare.png"
        ),
        guide=write_guide_pdf(
            doc, out_dir / f"{name}.guide.pdf", preview_png, _guide_title(name, source_image)
        ),
    )


def _guide_title(name: str, source_image: Path | None) -> str:
    return Path(source_image).name if source_image is not None else name


def compare_multicolor_image(
    target: Target,
    transmission: np.ndarray,
    cfg: GeneratorConfig,
    colors: tuple[str, ...] | list[str],
    original_rgb: np.ndarray | None = None,
    metrics: ColorMetrics | None = None,
    panel: int = COMPARE_PANEL,
) -> np.ndarray:
    """3 panels (original crop | colour target | result) over the palette swatches -> uint8 RGB."""
    from stringart.generator.darkness import compose_filter_rgb
    from stringart.generator.palette import manual_palette, swatches, target_preview_rgb

    def fit(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (panel, panel), interpolation=cv2.INTER_AREA)

    if original_rgb is not None:
        orig = crop_and_resize(original_rgb, target.crop, panel)
    else:
        orig = np.full((panel, panel, 3), 128, dtype=np.uint8)
    bg = cfg.thread.background
    score = "" if metrics is None else f" dE00 {metrics.delta_e:.1f}"
    row = np.hstack(
        [
            _label(fit(orig), "original"),
            _label(fit(target_preview_rgb(target, bg)), "colour target"),
            _label(fit(compose_filter_rgb(transmission, bg)), f"result ({cfg.num_pins} pins){score}"),
        ]
    )
    return np.vstack([row, swatches(manual_palette(list(colors)), row.shape[1])])


def export_multicolor(
    out_dir: Path,
    name: str,
    cfg: GeneratorConfig,
    target: Target,
    result: MulticolorResult,
    source_image: Path | None = None,
    original_rgb: np.ndarray | None = None,
    preview_size: int = PREVIEW_SIZE,
) -> ExportPaths:
    """Multicolor counterpart of `export_all`: schema v2 JSON, TXT by colour parts, preview, compare,
    guide PDF by colour parts."""
    from stringart.generator.guide import write_guide_pdf
    from stringart.generator.multicolor import multicolor_preview

    out_dir = Path(out_dir)
    metrics = compute_color_metrics(target, result.transmission, cfg.thread.background)
    doc = build_multicolor_file(cfg, result, metrics, source_image, target.crop)
    compare = compare_multicolor_image(target, result.transmission, cfg, result.colors, original_rgb, metrics)
    preview_png = _save_rgb(multicolor_preview(result, cfg, preview_size), out_dir / f"{name}.preview.png")
    return ExportPaths(
        json=write_sequence_json(doc, out_dir / f"{name}.stringart.json"),
        txt=write_sequence_txt(doc, out_dir / f"{name}.sequence.txt"),
        preview=preview_png,
        compare=_save_rgb(compare, out_dir / f"{name}.compare.png"),
        guide=write_guide_pdf(
            doc, out_dir / f"{name}.guide.pdf", preview_png, _guide_title(name, source_image)
        ),
    )
