"""Generator: image -> pin sequence (docs/03).

`generate_from_image` runs the whole pipeline (preprocess -> solver -> export); it is shared by
the CLI (task 1.7) and the UI (task 4.1).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stringart.config import GeneratorConfig
    from stringart.generator.export import ExportPaths, SequenceFile
    from stringart.generator.preprocess import CropBox


@dataclass(frozen=True)
class GenerateOutput:
    """Paths written by the pipeline and the validated JSON document."""

    paths: ExportPaths
    target_png: Path
    document: SequenceFile


def generate_from_image(
    image: Path,
    cfg: GeneratorConfig,
    out_dir: Path,
    name: str | None = None,
    crop: CropBox | None = None,
    progress: Callable[[int, int], None] | None = None,
    snapshot: Callable[[list[int]], None] | None = None,
    snapshot_every: int = 250,
) -> GenerateOutput:
    """Preprocess `image`, solve and write name.{stringart.json,sequence.txt,preview,compare,target}.png.

    Solver by `cfg.algorithm`: greedy (refined when `refine.after_greedy`) or linear (v2).
    With `thread.colors` set: the multicolor solver (task 5.14) and a schema v2 document (5.15);
    `algorithm` / `refine` / `snapshot` do not apply.

    `snapshot` receives the partial sequence every `snapshot_every` lines (live preview, greedy only);
    `progress(done, total)` counts lines for greedy, and phase progress out of
    `v2.V2_PROGRESS_TOTAL` for the v2 stages (linear, refine after greedy)."""
    from stringart.generator.export import export_all, export_multicolor, load_sequence_file
    from stringart.generator.greedy import solve_greedy
    from stringart.generator.preprocess import load_alpha, load_image, preprocess, save_target_png
    from stringart.generator.v2 import refine_greedy, solve_linear

    image = Path(image)
    out_dir = Path(out_dir)
    name = name or image.stem
    rgb = load_image(image)
    target = preprocess(rgb, cfg, crop, load_alpha(image))
    if cfg.thread.colors:
        from stringart.generator.multicolor import solve_multicolor

        mc = solve_multicolor(target, cfg, progress=progress)
        paths = export_multicolor(out_dir, name, cfg, target, mc, image, rgb)
        target_png = save_target_png(target, out_dir / f"{name}.target.png")
        return GenerateOutput(paths=paths, target_png=target_png, document=load_sequence_file(paths.json))
    if cfg.algorithm == "linear":
        result = solve_linear(target, cfg, progress)
    else:
        result = solve_greedy(target, cfg, progress, snapshot=snapshot, snapshot_every=snapshot_every)
        if cfg.refine.after_greedy:
            result = refine_greedy(target, cfg, result, progress)
    paths = export_all(out_dir, name, cfg, target, result, image, rgb)
    target_png = save_target_png(target, out_dir / f"{name}.target.png")
    return GenerateOutput(paths=paths, target_png=target_png, document=load_sequence_file(paths.json))
