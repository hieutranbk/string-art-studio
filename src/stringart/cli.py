"""Command line interface. Spec: docs/06 §6. Roadmap tasks 1.7, 2.5."""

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
    seed: int | None = typer.Option(None, "--seed", help="Override seed"),
    crop: str | None = typer.Option(None, "--crop", help="Square crop 'x,y,size' (default: centered)"),
    name: str | None = typer.Option(None, "--name", help="Output base name (default: image stem)"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No progress bar"),
) -> None:
    """Generate a pin sequence (*.stringart.json) from an image."""
    from tqdm import tqdm

    from stringart.config import ConfigError, load_generator_config
    from stringart.generator import generate_from_image

    crop_box = _parse_crop(crop)
    overrides = {"num_pins": pins, "max_lines": max_lines, "line_weight": line_weight, "seed": seed}
    try:
        cfg = load_generator_config(config, overrides)
    except ConfigError as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(2) from err

    bar = None if quiet else tqdm(total=cfg.max_lines, unit="line", desc="greedy", leave=False)

    def progress(done: int, total: int) -> None:
        if bar is not None:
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
    typer.echo(
        f"{s.num_lines} lines in {s.elapsed_s:.2f}s ({s.stop_reason}); "
        f"MSE {s.mse:.4f}, SSIM {s.ssim:.3f}; thread {s.thread_length_m:.1f} m"
    )
    for p in (out.paths.json, out.paths.txt, out.paths.preview, out.paths.compare, out.target_png):
        typer.echo(f"  {p}")


@app.command()
def render(
    sequence: Path = typer.Argument(..., exists=True, help="*.stringart.json"),
    scene: Path = typer.Option(Path("configs/scene/minimal_bg.yaml"), "-s", "--scene"),
    output: Path | None = typer.Option(None, "-o", "--output"),
    duration: float | None = typer.Option(None, "--duration", help="Target total duration (s)"),
    lines_per_second: float | None = typer.Option(None, "--lines-per-second"),
    preview: bool = typer.Option(False, "--preview", help="Half resolution, 15 fps, no motion blur"),
) -> None:
    """Render a making-of video from a sequence file."""
    raise typer.Exit(_todo("render", "2.5"))


def _todo(name: str, task: str) -> int:
    typer.echo(f"'{name}' is not implemented yet (roadmap task {task}).", err=True)
    return 1


if __name__ == "__main__":
    app()
