"""Windows launcher (task 4.5): run.bat + scripts/ensure_env.py install-stamp logic."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load_ensure_env():
    spec = importlib.util.spec_from_file_location("ensure_env", REPO / "scripts" / "ensure_env.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ee = _load_ensure_env()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "x"\n', encoding="utf-8")
    return root


def test_hash_ignores_line_endings(repo: Path) -> None:
    lf = ee.pyproject_hash(repo)
    (repo / "pyproject.toml").write_bytes(b'[project]\r\nname = "x"\r\n')
    assert ee.pyproject_hash(repo) == lf
    (repo / "pyproject.toml").write_text('[project]\nname = "y"\n', encoding="utf-8")
    assert ee.pyproject_hash(repo) != lf


def test_stamp_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / ee.STAMP_NAME
    assert ee.read_stamp(path) is None
    ee.write_stamp(path, "abc", frozenset({"ui", "dev"}))
    assert ee.read_stamp(path) == ("abc", frozenset({"dev", "ui"}))
    ee.write_stamp(path, "abc", frozenset())
    assert ee.read_stamp(path) == ("abc", frozenset())


def test_install_reason() -> None:
    ui = frozenset({"ui"})
    assert ee.install_reason(None, "h", ui, []) == "first install"
    assert ee.install_reason(("old", ui), "h", ui, []) == "pyproject.toml changed"
    assert ee.install_reason(("h", frozenset()), "h", ui, []).startswith("new extras: ui")
    assert ee.install_reason(("h", ui), "h", ui, ["gradio"]).startswith("missing modules")
    assert ee.install_reason(("h", frozenset({"dev", "ui"})), "h", ui, []) is None


def test_pip_command() -> None:
    cmd = ee.pip_install_command(frozenset({"ui", "dev"}))
    assert cmd[0] == sys.executable
    assert cmd[-2:] == ["-e", ".[dev,ui]"]
    assert ee.pip_install_command(frozenset())[-1] == "."


def test_ensure_installs_once_then_skips(repo: Path, tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, cwd, check):
        calls.append(cmd)
        assert cwd == repo and check
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ee, "missing_modules", lambda extras: [])
    prefix = tmp_path / "venv"
    prefix.mkdir()
    ui = frozenset({"ui"})
    assert ee.ensure(ui, repo=repo, prefix=prefix, run=fake_run) is True
    assert ee.ensure(ui, repo=repo, prefix=prefix, run=fake_run) is False
    assert ee.ensure(ui, force=True, repo=repo, prefix=prefix, run=fake_run) is True
    assert len(calls) == 2

    # a dev install keeps "ui" in the stamp, so run.bat (extras ui) does not reinstall
    assert ee.ensure(frozenset({"dev"}), repo=repo, prefix=prefix, run=fake_run) is True
    assert ee.read_stamp(prefix / ee.STAMP_NAME)[1] == frozenset({"dev", "ui"})
    assert ee.ensure(ui, repo=repo, prefix=prefix, run=fake_run) is False

    (repo / "pyproject.toml").write_text('[project]\nname = "z"\n', encoding="utf-8")
    assert ee.ensure(ui, repo=repo, prefix=prefix, run=fake_run) is True
    assert ee.read_stamp(prefix / ee.STAMP_NAME)[1] == ui  # changed pyproject: only what was reinstalled
    assert len(calls) == 4


def test_failed_pip_writes_no_stamp(repo: Path, tmp_path: Path, monkeypatch) -> None:
    def failing_run(cmd, cwd, check):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(ee, "missing_modules", lambda extras: [])
    with pytest.raises(subprocess.CalledProcessError):
        ee.ensure(frozenset({"ui"}), repo=repo, prefix=tmp_path, run=failing_run)
    assert not (tmp_path / ee.STAMP_NAME).exists()


def test_missing_modules_in_this_venv() -> None:
    assert ee.missing_modules(frozenset({"ui"})) == []  # dev venv has the UI extra
    ee.REQUIRED_MODULES["nope"] = ("surely_not_a_module_xyz",)
    try:
        assert ee.missing_modules(frozenset({"nope"})) == ["surely_not_a_module_xyz"]
    finally:
        del ee.REQUIRED_MODULES["nope"]


def test_run_bat_is_crlf_and_wired() -> None:
    raw = (REPO / "run.bat").read_bytes()
    assert raw.count(b"\n") == raw.count(b"\r\n"), "run.bat needs CRLF line endings (goto/labels)"
    text = raw.decode("ascii")
    assert r"scripts\setup.ps1" in text and "-User" in text
    assert r"scripts\ensure_env.py" in text
    assert "-m stringart ui %*" in text
    assert (REPO / "scripts" / "setup.ps1").is_file()
    setup = (REPO / "scripts" / "setup.ps1").read_text(encoding="utf-8")
    assert "[switch]$User" in setup and "ensure_env.py" in setup
