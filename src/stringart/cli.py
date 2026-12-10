"""Command line interface. Spec: docs/06 §6. Roadmap tasks 1.7, 2.5."""

from pathlib import Path

import typer

from stringart import __version__

app = typer.Typer(help="StringArt Studio: generate string art sequences and render making-of videos.")


@app.command()
def version() -> None:
    """Print version."""
    typer.echo(__version__)


@app.command()
def generate(
    image: Path = typer.Argument(..., exists=True, help="Input image"),
    config: Path = typer.Option(Path("configs/generator/default.yaml"), "-c", "--config"),
    output: Path = typer.Option(Path("outputs"), "-o", "--output"),
    pins: int | None = typer.Option(None, "--pins", help="Override num_pins"),
    max_lines: int | None = typer.Option(None, "--max-lines", help="Override max_lines"),
    line_weight: int | None = typer.Option(None, "--line-weight", help="Override line_weight (0..255)"),
) -> None:
    """Generate a pin sequence (*.stringart.json) from an image."""
    raise typer.Exit(_todo("generate", "1.7"))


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
