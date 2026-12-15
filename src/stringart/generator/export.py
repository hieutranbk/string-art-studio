"""JSON / TXT / preview PNG / compare PNG (guide PDF: task 4.2).
Spec: docs/02 §4, docs/03 §7. Roadmap tasks 1.6, 4.2.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from stringart.config import GeneratorConfig, PinNumbering
from stringart.generator.darkness import compose_rgb, render_brightness
from stringart.generator.greedy import GreedyResult, contact_radius
from stringart.generator.metrics import Metrics, compute_metrics, error_map, thread_length_m
from stringart.generator.preprocess import PIN_MARGIN_PX, CropBox, Target, crop_and_resize, target_preview
from stringart.generator.v2 import V2Result
from stringart.geometry.pins import indices_to_labels, labels_to_indices, pin_positions_for_image

FORMAT_NAME = "stringart-sequence"
FORMAT_VERSION = 1
ALGORITHM_VERSION = "1.0"
ALGORITHM_VERSIONS = {"greedy": ALGORITHM_VERSION, "linear": "2.0"}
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
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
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


class SequenceFile(_Model):
    """`*.stringart.json`. `sequence` holds pin labels (first_index-based, default 1-based)."""

    format: Literal["stringart-sequence"] = FORMAT_NAME
    version: Literal[1] = FORMAT_VERSION
    created_at: datetime
    source_image: SourceImageInfo | None = None
    board: BoardInfo
    thread: ThreadInfo
    algorithm: AlgorithmInfo
    stats: StatsInfo
    sequence: list[int]

    @model_validator(mode="after")
    def _check_sequence(self) -> SequenceFile:
        n, first = self.board.num_pins, self.board.pin_numbering.first_index
        if len(self.sequence) < 1:
            raise ValueError("sequence must contain at least the start pin")
        if len(self.sequence) - 1 != self.stats.num_lines:
            raise ValueError(
                f"stats.num_lines={self.stats.num_lines} but sequence has {len(self.sequence) - 1}"
            )
        bad = [p for p in self.sequence if not first <= p < first + n]
        if bad:
            raise ValueError(f"pin labels out of range [{first}, {first + n - 1}]: {bad[:5]}")
        if any(a == b for a, b in zip(self.sequence[:-1], self.sequence[1:], strict=True)):
            raise ValueError("sequence contains a zero-length line (same pin twice in a row)")
        return self

    def indices(self) -> np.ndarray:
        """0-based pin indices (int64)."""
        return labels_to_indices(self.sequence, self.board.num_pins, self.board.pin_numbering.first_index)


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
    src = None
    if source_image is not None:
        p = Path(source_image)
        src = SourceImageInfo(file=p.name, sha1=file_sha1(p) if p.is_file() else None, crop=crop)
    params = {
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
        source_image=src,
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


def write_sequence_json(doc: SequenceFile, path: Path) -> Path:
    """Write a validated document as pretty JSON (sequence on one line)."""
    data = json.loads(doc.model_dump_json())
    seq = data.pop("sequence")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    text = text[: text.rfind("}")].rstrip() + ',\n  "sequence": ' + json.dumps(seq) + "\n}\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_sequence_txt(doc: SequenceFile, path: Path) -> Path:
    """One pin label per line (docs/03 §7)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(p) for p in doc.sequence) + "\n", encoding="utf-8")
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
    """Compute metrics and write name.stringart.json / .sequence.txt / .preview.png / .compare.png."""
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
    return ExportPaths(
        json=write_sequence_json(doc, out_dir / f"{name}.stringart.json"),
        txt=write_sequence_txt(doc, out_dir / f"{name}.sequence.txt"),
        preview=_save_rgb(preview, out_dir / f"{name}.preview.png"),
        compare=_save_rgb(
            compare_image(target, result.brightness, cfg, original_rgb), out_dir / f"{name}.compare.png"
        ),
    )
