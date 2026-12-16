"""Command line interface. Spec: docs/06 §6. Roadmap tasks 1.7, 2.5, 4.1 (ui)."""

from pathlib import Path

import typer

from stringart import __version__

app = typer.Typer(help="StringArt Studio: generate string art sequences and render making-of videos.")


@app.command()
def version() -> None:
    """Print version."""
    typer.echo(__version__)


def _parse_crop(value: str | None) -> tuple[int, int, int] | None:
    if value is None:
        return None
    parts = value.replace(" ", "").split(",")
    if len(parts) != 3 or not all(p.lstrip("-").isdigit() for p in parts):
        raise typer.BadParameter("expected 'x,y,size' in source pixels, e.g. 110,0,300", param_hint="--crop")
    x, y, size = (int(p) for p in parts)
    return (x, y, size)


@app.command()
def generate(
    image: Path = typer.Argument(..., exists=True, dir_okay=False, help="Input image"),
    config: Path = typer.Option(Path("configs/generator/default.yaml"), "-c", "--config"),
    output: Path = typer.Option(Path("outputs"), "-o", "--output", help="Output directory"),
    pins: int | None = typer.Option(None, "--pins", help="Override num_pins"),
    max_lines: int | None = typer.Option(None, "--max-lines", help="Override max_lines"),
    line_weight: int | None = typer.Option(None, "--line-weight", help="Override line_weight (0..255)"),
    min_distance: int | None = typer.Option(None, "--min-distance", help="Override min_distance (pins)"),
    seed: int | None = typer.Option(None, "--seed", help="Override seed"),
    algorithm: str | None = typer.Option(
        None, "--algorithm", "-a", help="greedy (v1) or linear (v2: LS + refine + one thread)"
    ),
    refine: bool | None = typer.Option(
        None, "--refine/--no-refine", help="greedy: refine its lines and re-thread (refine.after_greedy)"
    ),
    crop: str | None = typer.Option(None, "--crop", help="Square crop 'x,y,size' (default: centered)"),
    cutout_bg: str | None = typer.Option(
        None, "--cutout-bg", help="background-removed PNG: removed background is 'light' (default) or 'dark'"
    ),
    colors: str | None = typer.Option(
        None,
        "--colors",
        help="Multicolor: 'auto' / 'auto:K' (automatic palette of K threads, default 4) or comma-separated "
        "thread names / #rrggbb (thread.colors; see the palette command)",
    ),
    name: str | None = typer.Option(None, "--name", help="Output base name (default: image stem)"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No progress bar"),
) -> None:
    """Generate a pin sequence (*.stringart.json) from an image (schema v2 with --colors)."""
    from tqdm import tqdm

    from stringart.config import (
        ConfigError,
        load_generator_config,
        pin_gap_mm,
        recommended_generator_params,
    )
    from stringart.generator import generate_from_image

    crop_box = _parse_crop(crop)
    overrides = {
        "num_pins": pins,
        "max_lines": max_lines,
        "line_weight": line_weight,
        "min_distance": min_distance,
        "seed": seed,
        "algorithm": algorithm,
        "refine.after_greedy": refine,
        "preprocess.alpha_background": cutout_bg,
    }
    try:
        if colors is not None and not colors.strip().lower().startswith("auto"):
            from stringart.generator.palette import manual_palette

            overrides["thread.colors"] = list(manual_palette(colors.split(",")).colors)
        if pins is not None and pins != load_generator_config(config).num_pins:
            # another pin count: lines / weight / spacing not given follow the recommendation
            rec = recommended_generator_params(pins)
            auto = {k: v for k, v in rec.items() if overrides.get(k) is None}
            overrides |= auto
            if auto and not quiet:
                typer.echo(
                    "Note: --pins " + str(pins) + ": " + ", ".join(f"{k}={v}" for k, v in auto.items())
                )
        cfg = load_generator_config(config, overrides)
        if colors is not None and colors.strip().lower().startswith("auto"):
            from stringart.generator.palette import palette_for_image

            head, _, k = colors.strip().partition(":")
            if head.lower() != "auto" or (k and not k.isdigit()):
                raise ValueError(f"--colors {colors!r}: expected 'auto' or 'auto:K'")
            pal, _ = palette_for_image(image, cfg, crop_box, int(k or 4))
            cfg = cfg.model_copy(
                update={"thread": cfg.thread.model_copy(update={"colors": list(pal.colors)})}
            )
            if not quiet:
                typer.echo("Palette: " + ", ".join(pal.names))
    except (ConfigError, ValueError) as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err

    gap = pin_gap_mm(cfg.num_pins, cfg.board.diameter_mm, cfg.board.pin_diameter_mm)
    if gap < cfg.board.pin_diameter_mm and not quiet:
        typer.echo(
            f"Warning: {cfg.num_pins} pins on a {cfg.board.diameter_mm:g} mm board leave {gap:.2f} mm "
            "between pins (too dense to nail); use a larger board.diameter_mm or fewer pins",
            err=True,
        )
    desc = "multicolor" if cfg.thread.colors else "linear (v2)" if cfg.algorithm == "linear" else "greedy"
    bar = None if quiet else tqdm(total=cfg.max_lines, unit="line", desc=desc, leave=False)

    def progress(done: int, total: int) -> None:
        if bar is None:
            return
        if total != bar.total:  # v2 stage (phase progress out of V2_PROGRESS_TOTAL)
            bar.reset(total)
            bar.unit, bar.unit_scale = "", 1.0 / total * 100
            bar.set_description("linear (v2)" if cfg.algorithm == "linear" else "refine")
        bar.update(done - bar.n)

    try:
        out = generate_from_image(image, cfg, output, name, crop_box, progress)
    except (ValueError, OSError) as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err
    finally:
        if bar is not None:
            bar.close()

    s = out.document.stats
    extra = s.model_extra or {}
    bridges = f", {extra['bridges']} bridges" if "bridges" in extra else ""
    if out.document.is_multicolor:
        per = ", ".join(f"{t.name or t.color} {len(t.sequence) - 1}" for t in out.document.threads or [])
        typer.echo(
            f"{s.num_lines} lines in {s.elapsed_s:.2f}s ({s.stop_reason}; {per}; "
            f"{len(out.document.order or [])} parts); dE00 {extra['delta_e']:.2f}, "
            f"SSIM L* {extra['ssim_l']:.3f}; thread {s.thread_length_m:.1f} m"
        )
    else:
        typer.echo(
            f"{s.num_lines} lines in {s.elapsed_s:.2f}s ({s.stop_reason}{bridges}); "
            f"MSE {s.mse:.4f}, SSIM {s.ssim:.3f}; thread {s.thread_length_m:.1f} m"
        )
    for p in (
        out.paths.json,
        out.paths.txt,
        out.paths.preview,
        out.paths.compare,
        out.paths.guide,
        out.target_png,
    ):
        typer.echo(f"  {p}")


@app.command()
def palette(
    image: Path = typer.Argument(..., exists=True, dir_okay=False, help="Input image (PNG cutout or photo)"),
    config: Path = typer.Option(Path("configs/generator/default.yaml"), "-c", "--config"),
    output: Path = typer.Option(Path("outputs"), "-o", "--output", help="Output directory"),
    k: int = typer.Option(4, "-k", "--colors-count", min=1, help="Threads in an automatic palette"),
    colors: str | None = typer.Option(
        None, "--colors", help="Manual palette: comma-separated thread names or #rrggbb (skips auto)"
    ),
    crop: str | None = typer.Option(None, "--crop", help="Square crop 'x,y,size' (default: as generate)"),
    cutout_bg: str | None = typer.Option(
        None, "--cutout-bg", help="Background-removed PNG: removed background is light | dark"
    ),
    name: str | None = typer.Option(None, "--name", help="Output base name (default: image stem)"),
) -> None:
    """Pick a thread palette for multicolor art and write a dithering preview (name.palette.png)."""
    import numpy as np
    from PIL import Image

    from stringart.config import ConfigError, load_generator_config
    from stringart.generator.darkness import check_light_background
    from stringart.generator.palette import (
        auto_palette,
        dither_preview,
        manual_palette,
        swatches,
        target_preview_rgb,
    )
    from stringart.generator.preprocess import preprocess

    try:
        cfg = load_generator_config(config, {"preprocess.alpha_background": cutout_bg})
        bg = cfg.thread.background
        check_light_background(bg)
        target = preprocess(image, cfg, _parse_crop(crop), with_color=True)
        if colors:
            pal = manual_palette([c for c in colors.split(",") if c.strip()])
        else:
            pal = auto_palette(target, bg, k=k)
    except (ConfigError, ValueError, OSError) as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err

    left, right = target_preview_rgb(target, bg), dither_preview(target, pal, bg)
    sheet = np.vstack([np.hstack([left, right]), swatches(pal, 2 * target.resolution)])
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name or image.stem}.palette.png"
    Image.fromarray(sheet, mode="RGB").save(path)
    err = "" if pal.error is None else f" (dither error dE00 {pal.error:.2f})"
    typer.echo(
        "Palette" + err + ": " + ", ".join(f"{n} {c}" for n, c in zip(pal.names, pal.colors, strict=True))
    )
    typer.echo(f"  thread.colors: [{', '.join(repr(c) for c in pal.colors)}]")
    typer.echo(f"  {path}")


SCENE_DIR = Path("configs") / "scene"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_scene(scene: Path | None, preset: str | None) -> Path:
    """-s path or --preset name -> existing YAML (relative paths also tried from the repo root)."""
    if scene is not None and preset is not None:
        raise typer.BadParameter("use either --scene or --preset, not both", param_hint="--preset")
    path = SCENE_DIR / f"{preset}.yaml" if preset is not None else scene or SCENE_DIR / "minimal_bg.yaml"
    for cand in (path, REPO_ROOT / path):
        if cand.is_file():
            return cand
    known = sorted(q.stem for q in (REPO_ROOT / SCENE_DIR).glob("*.yaml"))
    raise typer.BadParameter(
        f"scene not found: {path} (presets: {', '.join(known)})", param_hint="--scene/--preset"
    )


def _timing_overrides(duration: float | None, lines_per_second: float | None) -> dict[str, object]:
    """Scene overrides of --duration / --lines-per-second (render and cinematic-track)."""
    if duration is not None and lines_per_second is not None:
        raise typer.BadParameter("use either --duration or --lines-per-second", param_hint="--duration")
    overrides: dict[str, object] = {}
    if duration is not None:
        overrides |= {"timing.mode": "target_duration", "timing.target_duration_s": duration}
    if lines_per_second is not None:
        overrides |= {"timing.mode": "lines_per_second", "timing.lines_per_second": lines_per_second}
    return overrides


@app.command()
def guide(
    sequence: Path = typer.Argument(..., exists=True, dir_okay=False, help="*.stringart.json"),
    output: Path | None = typer.Option(None, "-o", "--output", help="Output PDF (default: next to the JSON)"),
    preview: Path | None = typer.Option(
        None, "--preview", dir_okay=False, help="Cover image (default: name.preview.png next to the JSON)"
    ),
) -> None:
    """Write the printable A4 stringing guide (name.guide.pdf) of a sequence file."""
    from pydantic import ValidationError

    from stringart.generator.export import load_sequence_file
    from stringart.generator.guide import write_guide_pdf

    try:
        doc = load_sequence_file(sequence)
    except (ValidationError, ValueError, OSError) as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err
    stem = sequence.name.removesuffix(".json").removesuffix(".stringart")
    if preview is None:
        candidate = sequence.with_name(f"{stem}.preview.png")
        preview = candidate if candidate.is_file() else None
    out = write_guide_pdf(doc, output or sequence.with_name(f"{stem}.guide.pdf"), preview)
    typer.echo(f"{doc.stats.num_lines} lines -> {out}")


def _default_video_path(sequence: Path, preview: bool) -> Path:
    stem = sequence.name.removesuffix(".json").removesuffix(".stringart")
    return sequence.with_name(stem + (".preview.mp4" if preview else ".mp4"))


@app.command()
def render(
    sequence: Path = typer.Argument(..., exists=True, dir_okay=False, help="*.stringart.json"),
    scene: Path | None = typer.Option(
        None, "-s", "--scene", help="Scene YAML (default configs/scene/minimal_bg.yaml)"
    ),
    preset: str | None = typer.Option(None, "--preset", help="Scene preset name in configs/scene/"),
    output: Path | None = typer.Option(
        None, "-o", "--output", help="Output .mp4 (default: next to the JSON)"
    ),
    duration: float | None = typer.Option(None, "--duration", help="Target total duration (s)"),
    lines_per_second: float | None = typer.Option(None, "--lines-per-second", help="Cruise speed (lines/s)"),
    preview: bool = typer.Option(False, "--preview", help="Half resolution, 15 fps"),
    audio: bool | None = typer.Option(
        None, "--audio/--no-audio", help="Tick SFX (+ music) soundtrack; default: the scene's audio.enabled"
    ),
    music: Path | None = typer.Option(
        None, "--music", exists=True, dir_okay=False, help="Background music file (turns the audio on)"
    ),
    hand_frames: Path | None = typer.Option(
        None,
        "--hand-frames",
        file_okay=False,
        help="Cinematic hand frames rendered by Blender (scripts/hands/blender_cinematic.py)",
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No progress bar"),
) -> None:
    """Render a making-of video from a sequence file."""
    from tqdm import tqdm

    from stringart.config import ConfigError, load_scene_config
    from stringart.render import preview_scene, render_video, unsupported_features
    from stringart.render.encoder import EncoderError

    overrides = _timing_overrides(duration, lines_per_second)
    if music is not None:
        overrides |= {"audio.music": str(music), "audio.enabled": True}
    if audio is not None:
        overrides["audio.enabled"] = audio
    scene_path = _resolve_scene(scene, preset)
    try:
        cfg = load_scene_config(scene_path, overrides)
    except ConfigError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err
    if preview:
        cfg = preview_scene(cfg)
    notes = unsupported_features(cfg)
    if notes and not quiet:
        typer.echo(f"Note: not rendered yet: {', '.join(notes)}", err=True)

    out_path = output or _default_video_path(sequence, preview)
    bar = None if quiet else tqdm(unit="frame", desc="render", leave=False)

    def progress(done: int, total: int) -> None:
        if bar is not None:
            bar.total = total
            bar.update(done - bar.n)

    try:
        res = render_video(sequence, cfg, out_path, progress, hand_frames)
    except (ValueError, OSError, EncoderError) as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err
    finally:
        if bar is not None:
            bar.close()

    tl = res.timeline
    typer.echo(
        f"{tl.n_frames} frames {res.width}x{res.height} @ {tl.fps:g} fps = {tl.duration_s:.2f}s, "
        f"{tl.num_lines} lines (cruise {tl.cruise_lines_per_second:.0f}/s); "
        f"rendered in {res.elapsed_s:.1f}s ({res.render_fps:.0f} fps)"
    )
    for p in (res.video, res.thumbnail, res.markers):
        typer.echo(f"  {p}")


@app.command("cinematic-track")
def cinematic_track(
    sequence: Path = typer.Argument(..., exists=True, dir_okay=False, help="*.stringart.json"),
    out_dir: Path = typer.Option(..., "-o", "--out", file_okay=False, help="Track / hand frames directory"),
    scene: Path | None = typer.Option(None, "-s", "--scene", help="Scene YAML"),
    preset: str | None = typer.Option(None, "--preset", help="Scene preset name in configs/scene/"),
    start: float = typer.Option(0.0, "--start", help="First second (video time)"),
    end: float | None = typer.Option(None, "--end", help="End second (default: end of the intro)"),
    detail: float = typer.Option(1.0, "--detail", min=0.25, max=4.0, help="Render px per output px"),
    duration: float | None = typer.Option(None, "--duration", help="As render --duration"),
    lines_per_second: float | None = typer.Option(None, "--lines-per-second", help="As render"),
    preview: bool = typer.Option(False, "--preview", help="Half resolution, 15 fps (as render --preview)"),
) -> None:
    """Export the hand track for Blender cinematic frames (experimental, task 5.11).

    Then: blender -b --python scripts/hands/blender_cinematic.py -- <out_dir>, and
    stringart render ... --hand-frames <out_dir> (same scene and options)."""
    from stringart.config import ConfigError, load_scene_config
    from stringart.render import preview_scene
    from stringart.render.cinematic import export_track

    try:
        cfg = load_scene_config(_resolve_scene(scene, preset), _timing_overrides(duration, lines_per_second))
    except ConfigError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err
    if preview:
        cfg = preview_scene(cfg)
    try:
        path = export_track(sequence, cfg, out_dir, start, end, detail)
    except (ValueError, OSError) as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err
    import json

    n = len(json.loads(path.read_text(encoding="utf-8"))["frames"])
    typer.echo(f"{n} hand frames -> {path}")


@app.command()
def ui(
    port: int | None = typer.Option(None, "--port", help="Server port (default: Gradio's 7860)"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open the browser"),
    share: bool = typer.Option(False, "--share", help="Public gradio.live link (off by default)"),
) -> None:
    """Open the web UI (Gradio): upload, crop, generate, render, download."""
    try:
        from stringart.ui.app import launch
    except ImportError as err:
        typer.echo(f'Error: {err}. Install the UI extra: python -m pip install -e ".[ui]"', err=True)
        raise typer.Exit(2) from err
    launch(port=port, open_browser=not no_browser, share=share)


if __name__ == "__main__":
    app()
