"""Printable A4 stringing guide (`name.guide.pdf`, reportlab).

Spec: docs/03 §7. Roadmap task 4.2. Built from a validated `SequenceFile` (v1 or v2) so any
*.stringart.json can get a guide: a cover page (board / thread data, preview, pin ring diagram,
how to read the table) then the pin table, 10 steps per row and 30 rows per page with a tick box
per row. Multicolor (v2) documents get one section per stringing part, headed by the thread colour.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from stringart.generator.export import SequenceFile

STEPS_PER_ROW = 10
ROWS_PER_PAGE = 30
PREVIEW_PX = 900  # the cover preview is downscaled to this (JPEG) to keep the PDF small

PAGE_W, PAGE_H = A4
MARGIN = 36.0
ROW_H = 22.0
LABEL_W = 74.0
CELL_W = 42.0
BOX_W = 26.0
TABLE_W = LABEL_W + STEPS_PER_ROW * CELL_W + BOX_W

_FONT_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
    ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/tahomabd.ttf"),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    ("/Library/Fonts/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf"),
)
_GRID = Color(0.55, 0.55, 0.55)
_SHADE = Color(0.94, 0.94, 0.94)
_INK = Color(0.1, 0.1, 0.1)
_MUTED = Color(0.4, 0.4, 0.4)


# ---------------------------------------------------------------- fonts


@dataclass(frozen=True)
class _Fonts:
    regular: str
    bold: str
    unicode: bool  # False: Helvetica, Vietnamese text is written without diacritics


@lru_cache(maxsize=1)
def _fonts() -> _Fonts:
    for regular, bold in _FONT_CANDIDATES:
        if Path(regular).is_file() and Path(bold).is_file():
            try:
                pdfmetrics.registerFont(TTFont("GuideSans", regular))
                pdfmetrics.registerFont(TTFont("GuideSans-Bold", bold))
            except Exception:  # noqa: BLE001 - a broken system font: try the next one
                continue
            return _Fonts("GuideSans", "GuideSans-Bold", True)
    return _Fonts("Helvetica", "Helvetica-Bold", False)


_ASCII = {"đ": "d", "Đ": "D", "–": "-", "≈": "~", "□": "[ ]", "✓": "ok", "↻": "cw", "↺": "ccw"}


def ascii_text(text: str) -> str:
    """Vietnamese text without diacritics (for the Helvetica fallback)."""
    for src, dst in _ASCII.items():
        text = text.replace(src, dst)
    decomposed = unicodedata.normalize("NFD", text)
    return (
        "".join(c for c in decomposed if not unicodedata.combining(c))
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


# ---------------------------------------------------------------- layout (pure, tested)


@dataclass(frozen=True)
class Section:
    """Header row of a stringing part (v1: the single thread)."""

    part: int  # 0-based part index
    thread: int  # 0-based thread index
    color: str
    name: str
    start_pin: int  # label of the pin the part starts from
    first_step: int  # 1-based step number (within the thread) of the first line in the part
    last_step: int
    thread_lines: int
    continued: bool = False


@dataclass(frozen=True)
class Row:
    """Up to `STEPS_PER_ROW` steps: step k goes to pin `pins[k - first_step]`."""

    first_step: int
    pins: tuple[int, ...]
    color: str


def guide_sections(doc: SequenceFile) -> list[tuple[Section, list[Row]]]:
    """Every stringing part with its rows of pins (1-based labels, steps numbered per thread)."""
    out: list[tuple[Section, list[Row]]] = []
    colors = doc.thread_colors()
    names = [t.name or t.color for t in doc.threads] if doc.threads else [str(doc.thread.color)]
    labels = [t.sequence for t in doc.threads] if doc.threads else [list(doc.sequence or [])]
    for j, part in enumerate(doc.parts()):
        seq = labels[part.thread]
        sec = Section(
            part=j,
            thread=part.thread,
            color=colors[part.thread],
            name=names[part.thread],
            start_pin=seq[part.start],
            first_step=part.start + 1,
            last_step=part.end,
            thread_lines=len(seq) - 1,
        )
        rows = [
            Row(step, tuple(seq[step : min(step + STEPS_PER_ROW, part.end + 1)]), sec.color)
            for step in range(part.start + 1, part.end + 1, STEPS_PER_ROW)
        ]
        out.append((sec, rows))
    return out


def paginate(sections: list[tuple[Section, list[Row]]]) -> list[list[Section | Row]]:
    """Table pages of at most `ROWS_PER_PAGE` lines; a section header takes one line, is never the
    last line of a page, and is repeated (``continued``) when a part goes on over a page break."""
    pages: list[list[Section | Row]] = []
    page: list[Section | Row] = []
    for sec, rows in sections:
        if len(page) >= ROWS_PER_PAGE - 1:  # no room for the header and one row
            pages.append(page)
            page = []
        page.append(sec)
        for row in rows:
            if len(page) >= ROWS_PER_PAGE:
                pages.append(page)
                page = [Section(**{**sec.__dict__, "continued": True})]
            page.append(row)
    if page:
        pages.append(page)
    return pages


def numbering_text(doc: SequenceFile) -> str:
    """Where pin 1 (first label) is and which way the labels increase."""
    nb = doc.board.pin_numbering
    where = {270.0: "ở đáy khung", 90.0: "ở đỉnh khung", 0.0: "ở bên phải", 180.0: "ở bên trái"}.get(
        float(nb.start_angle_deg) % 360.0, f"ở góc {nb.start_angle_deg:g}°"
    )
    turn = "ngược chiều kim đồng hồ" if nb.direction == "ccw" else "theo chiều kim đồng hồ"
    return f"Đinh {nb.first_index} {where}, số tăng dần {turn} (nhìn từ mặt trước)."


# ---------------------------------------------------------------- drawing


class _Writer:
    def __init__(self, canvas: Canvas, fonts: _Fonts) -> None:
        self.c = canvas
        self.f = fonts

    def text(
        self, x: float, y: float, s: str, size: float = 10, bold: bool = False, align: str = "left"
    ) -> None:
        s = s if self.f.unicode else ascii_text(s)
        self.c.setFont(self.f.bold if bold else self.f.regular, size)
        if align == "center":
            self.c.drawCentredString(x, y, s)
        elif align == "right":
            self.c.drawRightString(x, y, s)
        else:
            self.c.drawString(x, y, s)

    def width(self, s: str, size: float, bold: bool = False) -> float:
        s = s if self.f.unicode else ascii_text(s)
        return pdfmetrics.stringWidth(s, self.f.bold if bold else self.f.regular, size)

    def swatch(self, x: float, y: float, color: str, size: float = 10) -> None:
        self.c.setFillColor(HexColor(color))
        self.c.setStrokeColor(_GRID)
        self.c.setLineWidth(0.5)
        self.c.rect(x, y, size, size, stroke=1, fill=1)
        self.c.setFillColor(_INK)


def _label_step(num_pins: int) -> int:
    for step in (1, 2, 5, 10, 20, 25, 50, 100):
        if num_pins / step <= 40:
            return step
    return 100


def _pin_ring(w: _Writer, doc: SequenceFile, cx: float, cy: float, r: float) -> None:
    """Pin ring as seen from the front: every pin as a dot, labels every few pins, pin 1 highlighted,
    an arrow for the direction of increasing labels."""
    c = w.c
    nb = doc.board.pin_numbering
    n = doc.board.num_pins
    sign = 1.0 if nb.direction == "ccw" else -1.0
    first = nb.first_index

    def angle(i: int) -> float:
        return math.radians(nb.start_angle_deg) + sign * 2.0 * math.pi * i / n

    c.setStrokeColor(_GRID)
    c.setLineWidth(0.6)
    c.circle(cx, cy, r, stroke=1, fill=0)
    step = _label_step(n)
    dot = max(0.5, min(2.0, 0.9 * math.pi * r / n))
    c.setFillColor(_INK)
    for i in range(n):
        a = angle(i)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        c.circle(x, y, dot, stroke=0, fill=1)
        label = i + first
        if i == 0 or (label % step == 0 and n - i > step / 2):  # no label crowding pin 1
            c.setLineWidth(0.5)
            c.line(cx + (r + 2) * math.cos(a), cy + (r + 2) * math.sin(a),
                   cx + (r + 7) * math.cos(a), cy + (r + 7) * math.sin(a))  # fmt: skip
            lx, ly = cx + (r + 16) * math.cos(a), cy + (r + 16) * math.sin(a)
            w.text(lx, ly - 2.5, str(label), size=7.5 if i else 9, bold=i == 0, align="center")
    a0 = angle(0)
    c.setFillColor(HexColor("#c0392b"))
    c.circle(cx + r * math.cos(a0), cy + r * math.sin(a0), dot + 2.0, stroke=0, fill=1)
    # direction arrow: an arc inside the ring from pin 1 towards higher labels
    ra = r * 0.82
    span = sign * 2.0 * math.pi / 10.0
    pts = [
        (cx + ra * math.cos(a0 + span * t / 16), cy + ra * math.sin(a0 + span * t / 16)) for t in range(17)
    ]
    c.setStrokeColor(HexColor("#c0392b"))
    c.setLineWidth(1.4)
    path = c.beginPath()
    path.moveTo(*pts[0])
    for p in pts[1:]:
        path.lineTo(*p)
    c.drawPath(path, stroke=1, fill=0)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    d = math.atan2(y2 - y1, x2 - x1)
    for off in (2.6, -2.6):
        c.line(x2, y2, x2 - 7 * math.cos(d + off / 6), y2 - 7 * math.sin(d + off / 6))
    c.setFillColor(_INK)
    w.text(cx, cy + 4, f"{n} đinh", size=11, bold=True, align="center")
    w.text(cx, cy - 10, "nhìn từ mặt trước", size=8, align="center")


def _preview_reader(preview: Path | None) -> ImageReader | None:
    if preview is None or not Path(preview).is_file():
        return None
    img = Image.open(preview).convert("RGB")
    img.thumbnail((PREVIEW_PX, PREVIEW_PX), Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return ImageReader(buf)


def _cover(w: _Writer, doc: SequenceFile, title: str, preview: Path | None, pages: int) -> None:
    c = w.c
    top = PAGE_H - MARGIN
    w.text(MARGIN, top - 18, "Hướng dẫn đan String Art", size=20, bold=True)
    w.text(MARGIN, top - 36, title, size=11)
    c.setFillColor(_MUTED)
    w.text(PAGE_W - MARGIN, top - 36, doc.created_at.strftime("%Y-%m-%d %H:%M"), size=9, align="right")
    c.setFillColor(_INK)

    s = doc.stats
    nb = doc.board.pin_numbering
    info: list[tuple[str, str]] = [
        ("Khung tròn", f"đường kính {doc.board.diameter_mm:g} mm"),
        (
            "Số đinh",
            f"{doc.board.num_pins} (đánh số {nb.first_index}–{doc.board.num_pins - 1 + nb.first_index})",
        ),
        ("Số bước (dây)", f"{s.num_lines:,}".replace(",", ".")),
        ("Chiều dài chỉ", f"≈ {s.thread_length_m:,.0f} m".replace(",", ".")),
        ("Sợi chỉ", f"dày {doc.thread.width_mm:g} mm"),
        ("Màu nền", doc.thread.background),
        ("Số trang", str(pages)),
    ]
    y = top - 70
    for key, val in info:
        w.text(MARGIN, y, key, size=10, bold=True)
        w.text(MARGIN + 92, y, val, size=10)
        if key == "Màu nền":
            w.swatch(MARGIN + 92 + w.width(val, 10) + 6, y - 1, doc.thread.background)
        y -= 16

    y -= 6
    colors = doc.thread_colors()
    if doc.is_multicolor:
        w.text(MARGIN, y, "Chỉ màu", size=10, bold=True)
        y -= 15
        for k, t in enumerate(doc.threads or []):
            w.swatch(MARGIN, y - 1, t.color)
            w.text(
                MARGIN + 16,
                y,
                f"{k + 1}. {t.name or t.color}  {t.color}  ({len(t.sequence) - 1} dây)",
                size=9.5,
            )
            y -= 14
    else:
        w.text(MARGIN, y, "Màu chỉ", size=10, bold=True)
        w.swatch(MARGIN + 92, y - 1, colors[0])
        w.text(MARGIN + 108, y, colors[0], size=10)
        y -= 16

    img = _preview_reader(preview)
    box = 230.0
    if img is not None:
        x0, y0 = PAGE_W - MARGIN - box, top - 60 - box
        c.drawImage(img, x0, y0, box, box)
        c.setStrokeColor(_GRID)
        c.rect(x0, y0, box, box, stroke=1, fill=0)
        c.setFillColor(_MUTED)
        w.text(x0 + box / 2, y0 - 11, "Kết quả mô phỏng", size=8, align="center")
        c.setFillColor(_INK)

    ring_top = min(y, top - 60 - box - 24) - 10
    r = 135.0
    cy = ring_top - 30 - r
    _pin_ring(w, doc, PAGE_W / 2, cy, r)

    y = cy - r - 40
    steps = [
        numbering_text(doc),
        "Buộc đầu chỉ vào đinh bắt đầu ghi ở đầu mỗi phần, rồi kéo chỉ lần lượt tới từng đinh trong bảng, "
        "từ trái sang phải, hết hàng thì xuống hàng.",
        "Mỗi số là một bước: kéo chỉ thẳng tới đinh đó, vòng qua đinh rồi đi tiếp. "
        "Xong một hàng thì đánh dấu ô □ cuối hàng để không bị lạc khi nghỉ.",
        "Giữ chỉ căng đều tay; đan xong buộc nút ở đinh cuối cùng.",
    ]
    if doc.is_multicolor:
        steps.insert(
            2,
            "Tranh nhiều màu được đan theo từng phần: mỗi phần ghi rõ màu chỉ. Hết phần thì buộc tạm "
            "chỉ đang dùng ở đinh cuối, đổi sang chỉ của phần sau; "
            "phần sau cùng màu đi tiếp từ đúng đinh đã dừng.",
        )
    w.text(MARGIN, y, "Cách dùng", size=10.5, bold=True)
    y -= 15
    for i, line in enumerate(steps, 1):
        for k, chunk in enumerate(_wrap(w, line, PAGE_W - 2 * MARGIN - 16, 9)):
            if k == 0:
                w.text(MARGIN, y, f"{i}.", size=9)
            w.text(MARGIN + 16, y, chunk, size=9)
            y -= 12
        y -= 2


def _wrap(w: _Writer, text: str, width: float, size: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and w.width(trial, size) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def _section_text(sec: Section, doc: SequenceFile, n_parts: int) -> str:
    start = "(tiếp từ trang trước)" if sec.continued else f"bắt đầu ở đinh {sec.start_pin}"
    if not doc.is_multicolor:
        if sec.continued:
            return f"{sec.thread_lines} dây  ·  {start}"
        return f"Bắt đầu: buộc chỉ ở đinh {sec.start_pin}  ·  {sec.thread_lines} dây"
    return (
        f"Phần {sec.part + 1}/{n_parts}  ·  chỉ {sec.thread + 1} {sec.name} {sec.color}  ·  "
        f"dây {sec.first_step}–{sec.last_step} / {sec.thread_lines}  ·  {start}"
    )


def _table_page(
    w: _Writer,
    doc: SequenceFile,
    items: list[Section | Row],
    title: str,
    page_no: int,
    pages: int,
    n_parts: int,
) -> None:
    c = w.c
    top = PAGE_H - MARGIN
    w.text(MARGIN, top - 12, title, size=10, bold=True)
    c.setFillColor(_MUTED)
    w.text(PAGE_W - MARGIN, top - 12, f"Trang {page_no}/{pages}", size=9, align="right")
    c.setFillColor(_INK)
    x0 = (PAGE_W - TABLE_W) / 2
    y = top - 30
    # column header
    w.text(x0 + LABEL_W / 2, y - 12, "Bước", size=8, bold=True, align="center")
    for k in range(STEPS_PER_ROW):
        w.text(x0 + LABEL_W + (k + 0.5) * CELL_W, y - 12, f"+{k}", size=7, align="center")
    w.text(x0 + TABLE_W - BOX_W / 2, y - 12, "Xong", size=7.5, bold=True, align="center")
    y -= 18
    stripe = 0
    for item in items:
        y -= ROW_H
        if isinstance(item, Section):
            c.setFillColor(HexColor("#f6f1e7"))
            c.rect(x0, y, TABLE_W, ROW_H, stroke=0, fill=1)
            c.setFillColor(_INK)
            w.swatch(x0 + 6, y + 6, item.color, size=10)
            w.text(x0 + 22, y + 7.5, _section_text(item, doc, n_parts), size=9.5, bold=True)
            stripe = 0
            continue
        if stripe % 2:
            c.setFillColor(_SHADE)
            c.rect(x0, y, TABLE_W, ROW_H, stroke=0, fill=1)
            c.setFillColor(_INK)
        stripe += 1
        last = item.first_step + len(item.pins) - 1
        c.setFillColor(_MUTED)
        w.text(x0 + LABEL_W - 6, y + 7.5, f"{item.first_step}–{last}", size=8, align="right")
        c.setFillColor(_INK)
        for k, pin in enumerate(item.pins):
            w.text(x0 + LABEL_W + (k + 0.5) * CELL_W, y + 6.5, str(pin), size=12, bold=True, align="center")
        c.setStrokeColor(_GRID)
        c.setLineWidth(0.6)
        c.rect(x0 + TABLE_W - BOX_W / 2 - 5.5, y + 5.5, 11, 11, stroke=1, fill=0)
        c.setStrokeColor(_SHADE)
        c.setLineWidth(0.4)
        c.line(x0, y, x0 + TABLE_W, y)
        c.setStrokeColor(_GRID)
        c.setLineWidth(0.6)
        for x in (x0 + LABEL_W, x0 + TABLE_W - BOX_W):  # column rules (not across part headers)
            c.line(x, y, x, y + ROW_H)
    c.setFillColor(_MUTED)
    w.text(PAGE_W / 2, MARGIN - 14, numbering_text(doc), size=7.5, align="center")
    c.setFillColor(_INK)


def write_guide_pdf(
    doc: SequenceFile,
    path: Path,
    preview: Path | None = None,
    title: str | None = None,
    compress: bool = True,
) -> Path:
    """Write the A4 stringing guide of `doc` (docs/03 §7); `preview` (PNG) goes on the cover."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    title = title or (doc.source_image.file if doc.source_image else path.stem.removesuffix(".guide"))
    pages = paginate(guide_sections(doc))
    total = 1 + len(pages)
    canvas = Canvas(str(path), pagesize=A4, pageCompression=1 if compress else 0)
    canvas.setTitle(f"String Art guide: {title}")
    canvas.setAuthor("StringArt Studio")
    canvas.setCreator("StringArt Studio")
    w = _Writer(canvas, _fonts())
    _cover(w, doc, title, preview, total)
    canvas.showPage()
    n_parts = len(doc.parts())
    for i, items in enumerate(pages, 2):
        _table_page(w, doc, items, title, i, total, n_parts)
        canvas.showPage()
    canvas.save()
    return path


def guide_page_count(doc: SequenceFile) -> int:
    """Pages of `write_guide_pdf(doc)`: the cover plus the table pages."""
    return 1 + len(paginate(guide_sections(doc)))
