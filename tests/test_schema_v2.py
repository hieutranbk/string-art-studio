"""Task 5.15: schema v2 (threads + order), TXT by colour parts, v1 still read and rendered."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from typer.testing import CliRunner

from stringart.cli import app
from stringart.config import GeneratorConfig, load_scene_config
from stringart.generator import generate_from_image
from stringart.generator.darkness import relative_luminance, render_transmission
from stringart.generator.export import (
    SequenceFile,
    load_sequence_file,
    sequence_txt,
    write_sequence_json,
)
from stringart.generator.greedy import contact_radius
from stringart.generator.multicolor import solve_multicolor, stringing_order
from stringart.generator.palette import THREAD_COLORS
from stringart.generator.preprocess import PIN_MARGIN_PX, load_alpha, load_image, preprocess
from stringart.geometry.pins import pin_positions_for_image
from stringart.render import build_render

N, R = 48, 64
COLORS = [THREAD_COLORS[n] for n in ("black", "red", "skin")]

# a v1 file as written before task 5.15 (layout of the old writer: sequence last, on one line)
V1_TEXT = """\
{
  "format": "stringart-sequence",
  "version": 1,
  "created_at": "2026-12-10T10:00:00+07:00",
  "source_image": null,
  "board": {
    "shape": "circle",
    "diameter_mm": 500.0,
    "num_pins": 48,
    "pin_numbering": {
      "start_angle_deg": 270.0,
      "direction": "ccw",
      "first_index": 1
    }
  },
  "thread": {
    "color": "#1d2433",
    "width_mm": 0.15,
    "opacity": 0.180392,
    "background": "#f7f5ef"
  },
  "algorithm": {
    "name": "greedy",
    "version": "1.0",
    "params": {
      "resolution": 64
    }
  },
  "stats": {
    "num_lines": 6,
    "thread_length_m": 1.9,
    "mse": 0.03,
    "ssim": 0.4,
    "elapsed_s": 0.1
  },
  "sequence": [1, 20, 5, 30, 12, 40, 3]
}
"""

SMALL_SCENE = """\
output: { width: 160, height: 120, fps: 10, crf: 20 }
background: { type: solid, color: "#e0dcd4" }
board: { diameter_px: 110, center: [80, 60], rim_width_px: 6, face_noise: 0.0 }
pins: { radius_px: 1.2, inset_px: 3, labels_every: 0 }
hands: { enabled: false }
"""


def _v2(**over: object) -> dict:
    doc = json.loads(V1_TEXT)
    doc.pop("sequence")
    doc["version"] = 2
    doc["thread"].pop("color")
    doc["stats"]["num_lines"] = 5
    doc["threads"] = [
        {"color": "#000000", "name": "black", "sequence": [1, 20, 5, 30]},
        {"color": "#c8102e", "name": "red", "sequence": [10, 25, 2]},
    ]
    doc["order"] = [
        {"thread": 1, "start": 0, "end": 1},
        {"thread": 0, "start": 0, "end": 2},
        {"thread": 1, "start": 1, "end": 2},
        {"thread": 0, "start": 2, "end": 3},
    ]
    doc.update(over)
    return doc


# ---------------------------------------------------------------- stringing order


def test_stringing_order_covers_each_thread_in_contiguous_parts() -> None:
    lines = [700, 250, 59, 0]
    colors = [*COLORS, THREAD_COLORS["blue"]]
    parts = stringing_order(colors, lines, parts=4, min_part_lines=60)
    for k, n in enumerate(lines):
        own = [(a, b) for t, a, b in parts if t == k]
        assert [len(own)] == [{700: 4, 250: 4, 59: 1, 0: 0}[n]]
        if n:
            assert own[0][0] == 0 and own[-1][1] == n
            assert all(b1 == a2 for (_, b1), (a2, _) in zip(own[:-1], own[1:], strict=True))
            assert all(b - a >= min(60, n) for a, b in own)
    # first round: every colour with lines, light -> dark
    first = [t for t, a, _ in parts if a == 0]
    assert first == sorted(first, key=lambda k: -relative_luminance(colors[k]))
    assert parts[0][0] == 2 and parts[-1][0] == 0  # skin opens, black closes


def test_stringing_order_spreads_short_colours_over_rounds() -> None:
    parts = stringing_order(COLORS, [800, 130, 0], parts=4, min_part_lines=60)
    red = [i for i, (t, _, _) in enumerate(parts) if t == 1]
    assert len(red) == 2 and red[0] < len(parts) // 2 <= red[1]  # rounds 0 and 2 of 4
    with pytest.raises(ValueError, match="length"):
        stringing_order(COLORS, [1, 2])


# ---------------------------------------------------------------- validation


def test_v2_document_validates_and_exposes_threads() -> None:
    doc = SequenceFile.model_validate(_v2())
    assert doc.is_multicolor
    assert [list(q) for q in doc.thread_indices()] == [[0, 19, 4, 29], [9, 24, 1]]
    assert doc.thread_colors() == ["#000000", "#c8102e"]
    assert [(p.thread, p.start, p.end) for p in doc.parts()] == [(1, 0, 1), (0, 0, 2), (1, 1, 2), (0, 2, 3)]
    with pytest.raises(ValueError, match="multicolor"):
        doc.indices()


@pytest.mark.parametrize(
    ("over", "message"),
    [
        (
            {"order": [{"thread": 0, "start": 0, "end": 3}, {"thread": 1, "start": 1, "end": 2}]},
            "continue at 0",
        ),
        ({"order": [{"thread": 0, "start": 0, "end": 3}, {"thread": 1, "start": 0, "end": 1}]}, "cover"),
        ({"order": [{"thread": 2, "start": 0, "end": 1}]}, "2 threads"),
        ({"order": [{"thread": 0, "start": 0, "end": 4}]}, "past the end"),
        (
            {"order": [{"thread": 0, "start": 0, "end": 2}, {"thread": 0, "start": 1, "end": 3}]},
            "continue at 2",
        ),
        ({"sequence": [1, 2]}, "no top-level 'sequence'"),
        ({"threads": []}, "needs 'threads'"),
        ({"stats": {"num_lines": 6, "thread_length_m": 1, "elapsed_s": 0}}, "threads have 5"),
        ({"threads": [{"color": "#000000", "sequence": [1, 49]}]}, "out of range"),
        ({"threads": [{"color": "#000000", "sequence": [1, 1]}]}, "zero-length"),
    ],
)
def test_v2_rejects_broken_documents(over: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        SequenceFile.model_validate(_v2(**over))


def test_v1_rejects_v2_fields_and_needs_colour() -> None:
    v1 = json.loads(V1_TEXT)
    with pytest.raises(ValidationError, match="version 1 has no"):
        SequenceFile.model_validate(v1 | {"order": []})
    v1["thread"].pop("color")
    with pytest.raises(ValidationError, match="thread.color"):
        SequenceFile.model_validate(v1)


# ---------------------------------------------------------------- v1 unchanged


def test_old_v1_file_reads_writes_and_renders_as_before(tmp_path: Path) -> None:
    src = tmp_path / "old.stringart.json"
    src.write_text(V1_TEXT, encoding="utf-8")
    doc = load_sequence_file(src)
    assert not doc.is_multicolor and doc.threads is None and doc.order is None
    assert list(doc.indices()) == [0, 19, 4, 29, 11, 39, 2]
    assert [list(q) for q in doc.thread_indices()] == [list(doc.indices())]
    assert [(p.thread, p.start, p.end) for p in doc.parts()] == [(0, 0, 6)]
    # byte-identical layout (no 'threads' / 'order' keys appear)
    assert write_sequence_json(doc, tmp_path / "again.stringart.json").read_text(encoding="utf-8") == V1_TEXT
    assert sequence_txt(doc) == "1\n20\n5\n30\n12\n40\n3\n"
    scene_file = tmp_path / "s.yaml"
    scene_file.write_text(SMALL_SCENE, encoding="utf-8")
    setup = build_render(src, load_scene_config(scene_file))
    assert list(setup.canvas.sequence) == list(doc.indices()) and setup.canvas.num_lines == 6


# ---------------------------------------------------------------- multicolor export


@pytest.fixture(scope="module")
def mc_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, GeneratorConfig]:
    tmp = tmp_path_factory.mktemp("v2")
    size = 128
    yy, xx = np.mgrid[:size, :size]
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = (232, 180, 143)  # skin
    rgba[yy < size // 3, :3] = (200, 16, 46)  # red top
    rgba[(yy > 2 * size // 3) & (xx < size // 2), :3] = (30, 30, 30)
    rgba[..., 3] = np.where((xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (0.45 * size) ** 2, 255, 0)
    img = tmp / "mc.png"
    Image.fromarray(rgba).save(img)
    cfg = GeneratorConfig(
        num_pins=N, resolution=R, min_distance=5, max_lines=400, line_weight=70, recent_pins_window=3,
        thread={"background": "#ffffff", "colors": COLORS},
        preprocess={"auto_crop": "center", "face_importance": False, "clahe": False},
        multicolor={"parts": 3, "min_part_lines": 20},
    )  # fmt: skip
    out = generate_from_image(img, cfg, tmp / "out")
    return out.paths.json, cfg


def test_generate_with_colors_writes_valid_v2(mc_run: tuple[Path, GeneratorConfig]) -> None:
    path, cfg = mc_run
    doc = load_sequence_file(path)
    assert doc.version == 2 and doc.algorithm.name == "multicolor" and doc.thread.color is None
    assert doc.thread_colors() == [c for c in COLORS if c in doc.thread_colors()]
    assert {t.name for t in doc.threads or []} <= {"black", "red", "skin"}
    extra = doc.stats.model_extra or {}
    assert extra["lines_per_thread"] == [len(t.sequence) - 1 for t in doc.threads or []]
    assert extra["delta_e"] > 0 and -1 <= extra["ssim_l"] <= 1
    assert doc.algorithm.params["colors"] == COLORS
    text = path.read_text(encoding="utf-8")
    rows = text.splitlines()  # every path / part on one line
    seq_rows = [r for r in rows if '"sequence": [' in r]
    assert len(seq_rows) == len(doc.threads or []) and all(r.rstrip().endswith("]") for r in seq_rows)
    assert sum('{"thread": ' in r for r in rows) == len(doc.parts())
    for p in ("preview.png", "compare.png", "target.png", "sequence.txt"):
        assert (path.parent / f"mc.{p}").is_file()


def test_txt_parts_rebuild_each_thread(mc_run: tuple[Path, GeneratorConfig]) -> None:
    path, _ = mc_run
    doc = load_sequence_file(path)
    rows = (path.parent / "mc.sequence.txt").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("# stringart-sequence v2")
    rebuilt: dict[int, list[int]] = {}
    part = -1
    for row in rows:
        if row.startswith("# part"):
            part += 1
            thread = doc.parts()[part].thread
            assert f"thread {thread + 1} " in row
            pins: list[int] = []
            rebuilt.setdefault(thread, [])
        elif not row.startswith("#"):
            pins.append(int(row))
            if len(pins) > 1 or not rebuilt[thread]:
                rebuilt[thread].append(int(row))
            else:
                assert rebuilt[thread][-1] == int(row)  # a part starts where the last one ended
    assert part + 1 == len(doc.parts())
    assert [rebuilt[k] for k in range(len(doc.threads or []))] == [t.sequence for t in doc.threads or []]


def test_v2_threads_reproduce_the_final_image(mc_run: tuple[Path, GeneratorConfig]) -> None:
    """The colour-filter model is order-free: the stored paths alone give the exact solver canvas."""
    path, cfg = mc_run
    doc = load_sequence_file(path)
    img = path.parent.parent / "mc.png"
    result = solve_multicolor(preprocess(load_image(img), cfg, None, load_alpha(img)), cfg)  # deterministic
    kept = [list(q) for q in result.sequences if len(q) > 1]
    assert [list(q) for q in doc.thread_indices()] == kept
    xy = pin_positions_for_image(N, R, cfg.board.pin_numbering, PIN_MARGIN_PX)
    threads = list(zip([list(q) for q in doc.thread_indices()], doc.thread_colors(), strict=True))
    t = render_transmission(xy, threads, R, cfg.thread_opacity, contact_radius(cfg))
    np.testing.assert_array_equal(t, result.transmission)


def test_cli_generate_colors_and_render_v2(tmp_path: Path, mc_run: tuple[Path, GeneratorConfig]) -> None:
    path, _ = mc_run
    img = path.parent.parent / "mc.png"
    res = CliRunner().invoke(
        app,
        ["generate", str(img), "-o", str(tmp_path), "--pins", "48", "--max-lines", "150", "-q",
         "--colors", "black,red,#e8b48f"],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "dE00" in res.output and "parts" in res.output
    assert load_sequence_file(tmp_path / "mc.stringart.json").is_multicolor
    bad = CliRunner().invoke(app, ["generate", str(img), "-o", str(tmp_path), "--colors", "unicorn", "-q"])
    assert bad.exit_code == 2 and "unknown thread colour" in bad.output
    scene_file = tmp_path / "s.yaml"
    scene_file.write_text(SMALL_SCENE, encoding="utf-8")
    assert (
        build_render(path, load_scene_config(scene_file)).canvas.num_lines
        == load_sequence_file(path).stats.num_lines
    )  # task 5.16: v2 files render in colour


def test_cli_generate_auto_palette(tmp_path: Path, mc_run: tuple[Path, GeneratorConfig]) -> None:
    img = mc_run[0].parent.parent / "mc.png"
    res = CliRunner().invoke(
        app,
        [
            "generate",
            str(img),
            "-o",
            str(tmp_path),
            "--pins",
            "48",
            "--max-lines",
            "150",
            "--colors",
            "auto:3",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Palette: black" in res.output
    doc = load_sequence_file(tmp_path / "mc.stringart.json")
    assert doc.is_multicolor and len(doc.algorithm.params["colors"]) == 3
    bad = CliRunner().invoke(app, ["generate", str(img), "-o", str(tmp_path), "--colors", "auto:x", "-q"])
    assert bad.exit_code == 2 and "auto:K" in bad.output
