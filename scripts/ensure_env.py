"""Keep the project venv installed and up to date (stdlib only; run with the venv's python).

Used by ``run.bat`` on every start and by ``scripts/setup.ps1``. It reinstalls the package
(``pip install -e .[extras]``) only when ``pyproject.toml`` changed since the last install, when
more extras are asked for than were installed, or when the package cannot be imported. The state
is a small stamp file inside the venv, so a fresh or rebuilt venv always installs once.

    .venv\\Scripts\\python.exe scripts\\ensure_env.py             # extras: ui
    .venv\\Scripts\\python.exe scripts\\ensure_env.py --extras dev,ui --force
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STAMP_NAME = ".stringart-install"
REQUIRED_MODULES = {"": ("stringart", "numba", "skia"), "ui": ("gradio",)}


def pyproject_hash(repo: Path = REPO) -> str:
    """Hex SHA-256 of ``pyproject.toml`` (line endings normalised)."""
    data = (repo / "pyproject.toml").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def parse_extras(text: str) -> frozenset[str]:
    """``"dev, ui"`` -> ``{"dev", "ui"}``."""
    return frozenset(e.strip() for e in text.split(",") if e.strip())


def stamp_path(prefix: Path | None = None) -> Path:
    """Stamp file inside the active venv (``sys.prefix``)."""
    return Path(prefix or sys.prefix) / STAMP_NAME


def read_stamp(path: Path) -> tuple[str, frozenset[str]] | None:
    """(pyproject hash, installed extras) or None when missing / unreadable."""
    try:
        parts = path.read_text(encoding="utf-8").split()
    except OSError:
        return None
    if not parts:
        return None
    return parts[0], parse_extras(parts[1] if len(parts) > 1 else "")


def write_stamp(path: Path, digest: str, extras: frozenset[str]) -> None:
    path.write_text(f"{digest} {','.join(sorted(extras))}\n", encoding="utf-8")


def missing_modules(extras: frozenset[str]) -> list[str]:
    """Required top-level modules (base + per extra) that cannot be found."""
    names = [m for key in ("", *sorted(extras)) for m in REQUIRED_MODULES.get(key, ())]
    return [m for m in names if importlib.util.find_spec(m) is None]


def install_reason(
    stamp: tuple[str, frozenset[str]] | None,
    digest: str,
    extras: frozenset[str],
    missing: Sequence[str],
) -> str | None:
    """Why an install is needed, or None when the venv is up to date."""
    if stamp is None:
        return "first install"
    if stamp[0] != digest:
        return "pyproject.toml changed"
    if not extras <= stamp[1]:
        return f"new extras: {','.join(sorted(extras - stamp[1]))}"
    if missing:
        return f"missing modules: {', '.join(missing)}"
    return None


def pip_install_command(extras: frozenset[str]) -> list[str]:
    target = f".[{','.join(sorted(extras))}]" if extras else "."
    return [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-e", target]


def ensure(
    extras: frozenset[str],
    force: bool = False,
    repo: Path = REPO,
    prefix: Path | None = None,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    """Install when needed; True if pip ran. Raises CalledProcessError when pip fails."""
    path = stamp_path(prefix)
    digest = pyproject_hash(repo)
    stamp = read_stamp(path)
    reason = "forced" if force else install_reason(stamp, digest, extras, missing_modules(extras))
    if reason is None:
        return False
    print(f"== Installing StringArt Studio ({reason}); this can take a few minutes ...", flush=True)
    run(pip_install_command(extras), cwd=repo, check=True)
    keep = stamp[1] if stamp is not None and stamp[0] == digest else frozenset()
    write_stamp(path, digest, extras | keep)
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extras", default="ui", help="comma-separated pyproject extras (default: ui)")
    parser.add_argument("--force", action="store_true", help="reinstall even when up to date")
    args = parser.parse_args(argv)
    if sys.prefix == sys.base_prefix:
        print("Error: run this with the project venv's python (.venv\\Scripts\\python.exe).", file=sys.stderr)
        return 2
    try:
        ensure(parse_extras(args.extras), force=args.force)
    except subprocess.CalledProcessError as err:
        msg = f"Error: pip install failed (exit {err.returncode}). Check the internet connection."
        print(msg, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
