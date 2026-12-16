"""Task 4.2: printable A4 stringing guide (guide.pdf) for v1 and v2 documents."""

import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from stringart.cli import app
from stringart.generator import guide
from stringart.generator.export import SequenceFile, write_sequence_json
from stringart.generator.guide import (
    ROWS_PER_PAGE,
    STEPS_PER_ROW,
    Row,
    Section,
    ascii_text,
    guide_page_count,
    guide_sections,
    numbering_text,
    paginate,
    write_guide_pdf,
)

N = 48


def _base(version: int, num_lines: int) -> dict:
    return {
        "version": version,
        "created_at": "2026-12-16T10:00:00+07:00",
        "board": {"diameter_mm": 500.0, "num_pins": N, "pin_numbering": {}},
        "thread": {"width_mm": 0.15, "opacity": 0.2, "background": "#f7f5ef"},
        "algorithm": {"name": "greedy", "version": "1.0", "params": {}},
        "stats": {"num_lines": num_lines, "thread_length_m": 123.4, "elapsed_s": 1.0},
    }


def _path(n_lines: int, seed: int, start: int = 1) -> list[int]:
    rng = np.random.default_rng(seed)
    seq = [start]
    while len(seq) <= n_lines:
        p = int(rng.integers(1, N + 1))
        if p != seq[-1]:
            seq.append(p)
    return seq


def v1_doc(n_lines: int = 725) -> SequenceFile:
    d = _base(1, n_lines)
    d["thread"]["color"] = "#1d2433"
    d["sequence"] = _path(n_lines, 0, start=7)
    return SequenceFile.model_validate(d)


def v2_doc() -> SequenceFile:
    a, b = _path(120, 1), _path(35, 2, start=5)
    d = _base(2, 155)
    d["algorithm"]["name"] = "multicolor"
    d["threads"] = [
        {"color": "#1a1a1a", "name": "black", "sequence": a},
        {"color": "#c0392b", "name": "red", "sequence": b},
    ]
    d["order"] = [
        {"thread": 1, "start": 0, "end": 20},
        {"thread": 0, "start": 0, "end": 60},
        {"thread": 1, "start": 20, "end": 35},
        {"thread": 0, "start": 60, "end": 120},
    ]
    return SequenceFile.model_validate(d)


def test_rows_cover_the_whole_path_in_blocks_of_ten():
    doc = v1_doc()
    [(sec, rows)] = guide_sections(doc)
    assert sec.start_pin == 7 and sec.first_step == 1 and sec.last_step == 725
    assert all(len(r.pins) == STEPS_PER_ROW for r in rows[:-1]) and len(rows[-1].pins) == 5
    assert [p for r in rows for p in r.pins] == doc.sequence[1:]
    assert [r.first_step for r in rows[:3]] == [1, 11, 21]


def test_pages_hold_thirty_lines_and_headers_never_dangle():
    pages = paginate(guide_sections(v1_doc()))
    assert all(len(p) <= ROWS_PER_PAGE for p in pages)
    assert all(isinstance(p[0], Section) for p in pages)  # every page opens with its part header
    assert all(isinstance(p[-1], Row) for p in pages)
    assert [s.continued for p in pages for s in p if isinstance(s, Section)] == [False] + [True] * (
        len(pages) - 1
    )
    # 73 rows, 29 per page after the header -> 3 pages
    assert len(pages) == 3 and guide_page_count(v1_doc()) == 4


def test_v2_sections_follow_the_stringing_order():
    doc = v2_doc()
    secs = guide_sections(doc)
    assert [(s.thread, s.first_step, s.last_step) for s, _ in secs] == [
        (1, 1, 20),
        (0, 1, 60),
        (1, 21, 35),
        (0, 61, 120),
    ]
    assert secs[2][0].start_pin == doc.threads[1].sequence[20]  # the red thread goes on where it stopped
    assert all(r.color == s.color for s, rows in secs for r in rows)
    for sec, rows in secs:
        seq = doc.threads[sec.thread].sequence
        assert [p for r in rows for p in r.pins] == seq[sec.first_step : sec.last_step + 1]
    pages = paginate(secs)
    assert sum(isinstance(i, Row) for p in pages for i in p) == 2 + 6 + 2 + 6
    assert all(len(p) <= ROWS_PER_PAGE and isinstance(p[-1], Row) for p in pages)


def test_numbering_text_and_ascii_fallback():
    assert numbering_text(v1_doc()).startswith("Đinh 1 ở đáy khung, số tăng dần ngược chiều")
    assert ascii_text("Đinh 1 ở đáy, chỉ đỏ, 1–10 □") == "Dinh 1 o day, chi do, 1-10 [ ]"


def _helvetica(monkeypatch):
    monkeypatch.setattr(guide, "_fonts", lambda: guide._Fonts("Helvetica", "Helvetica-Bold", False))


def _pages(pdf: Path) -> int:
    return len(re.findall(rb"/Type /Page\b", pdf.read_bytes()))


def test_v1_pdf_content(tmp_path, monkeypatch):
    _helvetica(monkeypatch)  # readable text in an uncompressed PDF
    doc = v1_doc()
    preview = tmp_path / "p.preview.png"
    Image.new("RGB", (300, 300), (240, 230, 220)).save(preview)
    pdf = write_guide_pdf(doc, tmp_path / "p.guide.pdf", preview, "portrait.jpg", compress=False)
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and _pages(pdf) == guide_page_count(doc) == 4
    for text in (
        b"Huong dan dan String Art",
        b"portrait.jpg",
        b"Bat dau: buoc chi o dinh 7",
        b"Trang 4/4",
        b"(721-725)",
    ):
        assert text in data, text
    assert b"/Subtype /Image" in data


def test_v2_pdf_and_system_font(tmp_path):
    doc = v2_doc()
    pdf = write_guide_pdf(doc, tmp_path / "c.guide.pdf")  # system TTF when available, else Helvetica
    assert pdf.read_bytes().startswith(b"%PDF") and _pages(pdf) == guide_page_count(doc)


def test_v2_pdf_has_part_headers(tmp_path, monkeypatch):
    _helvetica(monkeypatch)
    pdf = write_guide_pdf(v2_doc(), tmp_path / "c.guide.pdf", compress=False)
    data = pdf.read_bytes()
    assert b"Phan 3/4" in data and b"chi 2 red #c0392b" in data and b"Chi mau" in data


def test_cli_guide(tmp_path):
    json_path = write_sequence_json(v1_doc(40), tmp_path / "x.stringart.json")
    Image.new("RGB", (64, 64), "white").save(tmp_path / "x.preview.png")
    res = CliRunner().invoke(app, ["guide", str(json_path)])
    assert res.exit_code == 0, res.output
    pdf = tmp_path / "x.guide.pdf"
    assert pdf.is_file() and _pages(pdf) == 2


@pytest.mark.parametrize("colors", [None, "black,red"])
def test_generate_writes_guide(tmp_path, colors):
    from stringart.config import GeneratorConfig
    from stringart.generator import generate_from_image
    from stringart.generator.palette import THREAD_COLORS

    img = np.full((96, 96, 3), 235, np.uint8)
    img[30:66, 20:76] = (40, 30, 160)
    src = tmp_path / "img.png"
    Image.fromarray(img).save(src)
    extra = {"thread": {"colors": [THREAD_COLORS[c] for c in colors.split(",")]}} if colors else {}
    cfg = GeneratorConfig.model_validate({"num_pins": N, "resolution": 64, "max_lines": 150, **extra})
    out = generate_from_image(src, cfg, tmp_path / "out")
    assert out.paths.guide == tmp_path / "out" / "img.guide.pdf"
    assert _pages(out.paths.guide) == guide_page_count(out.document)
