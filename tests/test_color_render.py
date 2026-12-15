"""Task 5.16: colour renderer (3-channel canvas, colour parts, thread changes by the hand)."""

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from stringart.config import PinNumbering, SceneConfig, TimingConfig
from stringart.generator.darkness import compose_filter_rgb, render_transmission
from stringart.generator.export import (
    AlgorithmInfo,
    BoardInfo,
    OrderPart,
    SequenceFile,
    StatsInfo,
    ThreadInfo,
    ThreadPath,
    write_sequence_json,
)
from stringart.generator.multicolor import stringing_order
from stringart.generator.preprocess import PIN_MARGIN_PX
from stringart.geometry.pins import indices_to_labels, pin_positions_for_image
from stringart.render import PartHands, build_render
from stringart.render.canvas import ColorThreadCanvas, ThreadCanvas
from stringart.render.compositor import Overlay
from stringart.render.scene import render_static_layers
from stringart.render.timeline import build_timeline

N = 48
R = 128
OPACITY = 46 / 255
FACE = "#f7f5ef"
COLORS = ["#000000", "#c8102e", "#e8b48f"]


def _scene(**extra: object) -> SceneConfig:
    cfg = {
        "output": {"width": 320, "height": 300, "fps": 10},
        "background": {"type": "solid", "color": "#30302a"},
        "board": {"diameter_px": 260, "center": [160.3, 150.6], "rim_width_px": 16, "face_noise": 0.0,
                  "face_color": FACE},
        "pins": {"radius_px": 2.0, "inset_px": 5, "labels_every": 0},
    }  # fmt: skip
    cfg.update(extra)
    return SceneConfig.model_validate(cfg)


def _path(n_lines: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seq = [int(rng.integers(0, N))]
    while len(seq) <= n_lines:
        j = int(rng.integers(0, N))
        if min(abs(j - seq[-1]), N - abs(j - seq[-1])) >= 4:
            seq.append(j)
    return np.array(seq)


THREADS = [(_path(n, s), c) for n, s, c in ((150, 1, COLORS[0]), (90, 2, COLORS[1]), (70, 3, COLORS[2]))]
PARTS = stringing_order(COLORS, [len(q) - 1 for q, _ in THREADS], parts=3, min_part_lines=25)


def _canvas(threads=THREADS, parts=PARTS) -> ColorThreadCanvas:  # noqa: ANN001
    layers = render_static_layers(_scene(), N, PinNumbering(), R)
    return ColorThreadCanvas(layers, threads, parts, N, PinNumbering(), OPACITY, R)


def _inside(cv: ThreadCanvas) -> np.ndarray:
    s = cv.size
    yy, xx = np.mgrid[0:s, 0:s]
    return (xx - (s - 1) / 2) ** 2 + (yy - (s - 1) / 2) ** 2 <= (s / 2 - s / R - 4) ** 2


def _preview(cv: ThreadCanvas, threads=THREADS) -> np.ndarray:  # noqa: ANN001
    s = cv.size
    xy = pin_positions_for_image(N, s, PinNumbering(), margin=PIN_MARGIN_PX * s / R)
    t = render_transmission(xy, [(q, c) for q, c in threads], s, OPACITY * s / R)
    return compose_filter_rgb(t, FACE)


# ---------------------------------------------------------------- canvas


def test_last_frame_matches_colour_preview() -> None:
    cv = _canvas()
    assert cv.num_lines == sum(len(q) - 1 for q, _ in THREADS)
    cv.commit_to(cv.num_lines)
    s = cv.size
    region = cv.compose()[cv.y0 : cv.y0 + s, cv.x0 : cv.x0 + s, :3].astype(np.float64) / 255
    preview = _preview(cv).astype(np.float64) / 255
    inside = _inside(cv)
    mse = float(np.mean((region[inside] - preview[inside]) ** 2))
    assert mse < 1e-5  # acceptance: < 1e-3; only the LUT rounding differs
    assert np.abs(cv.thread_rgb()[inside].astype(int) - _preview(cv)[inside].astype(int)).max() <= 1


def test_incremental_commits_equal_full_transmission() -> None:
    cv = _canvas()
    for k in (0, 5, 60, 61, 200, cv.num_lines):
        cv.commit_to(k)
    xy = cv.pins_local
    full = render_transmission(xy, [(q, c) for q, c in THREADS], cv.size, cv.alpha)
    np.testing.assert_allclose(cv.transmission, full, rtol=0, atol=1e-12)  # product order differs only


def test_single_black_thread_equals_monochrome_canvas() -> None:
    seq = THREADS[0][0]
    layers = render_static_layers(_scene(), N, PinNumbering(), R)
    mono = ThreadCanvas(layers, seq, N, PinNumbering(), OPACITY, R, "#000000")
    col = ColorThreadCanvas(
        layers, [(seq, "#000000")], [(0, 0, 50), (0, 50, 150)], N, PinNumbering(), OPACITY, R
    )
    for k in (37, 150):
        mono.commit_to(k)
        col.commit_to(k)
        np.testing.assert_array_equal(col.compose(), mono.compose())
        np.testing.assert_array_equal(col.render_frame(None, k, 0.4), mono.render_frame(None, k, 0.4))


def test_parts_map_global_lines_to_threads() -> None:
    cv = _canvas()
    assert cv.part_start[0] == 0 and cv.part_start[-1] == cv.num_lines
    for p, (k, a, b) in enumerate(cv.parts):
        g0 = int(cv.part_start[p])
        assert cv.part_of(g0) == p and cv.line_color(g0) == COLORS[k]
        np.testing.assert_array_equal(cv.line_pins[g0 : g0 + b - a, 0], THREADS[k][0][a:b])
        view = cv.part(p)
        assert view.num_lines == b - a and view.color == COLORS[k]
        assert list(view.sequence) == list(THREADS[k][0][a : b + 1])
        tip = (5.0, 7.0)
        np.testing.assert_array_equal(view.taut_path(1, tip), cv.taut_path(g0 + 1, tip))
        first = view.taut_path(-1, tip)
        assert tuple(first[0]) == cv.pin_frame(int(THREADS[k][0][a]))
    with pytest.raises(ValueError, match="does not fit"):
        _canvas(parts=[(0, 0, 999)])


def test_strand_uses_the_part_colour() -> None:
    cv = _canvas()
    frame = np.full((40, 60, 4), 255, np.uint8)
    cv.part(1).draw_strand(frame, np.array([[2.0, 20.0], [58.0, 20.0]]), 1.0)
    px = frame[20, 30, :3].astype(int)
    assert px[0] > px[1] + 100 and px[0] > px[2] + 100  # red thread on white


# ---------------------------------------------------------------- timeline


def test_thread_changes_are_inserted_as_pauses() -> None:
    cfg = TimingConfig(target_duration_s=60, color_change_s=3.0, holds=[{"at_progress": 0.5, "seconds": 1}])
    tl = build_timeline(300, cfg, 10, changes=[100, 150, 200])
    changes = [h for h in tl.holds if h.kind == "change"]
    assert [h.after_lines for h in changes] == [100, 150, 200] and all(h.seconds == 3.0 for h in changes)
    for h in changes:  # no line is strung during a change
        assert tl.line_end[h.after_lines - 1] <= h.start_s + 1e-9
        assert tl.line_start[h.after_lines] >= h.start_s + h.seconds - 1e-9
    at150 = [h for h in tl.holds if h.after_lines == 150]
    assert [h.kind for h in at150] == ["hold", "change"] and at150[1].start_s == pytest.approx(
        at150[0].start_s + 1
    )
    assert tl.duration_s == pytest.approx(60)
    m = tl.markers()
    assert len(m["color_changes"]) == 3 and len(m["holds"]) == 1


def test_changes_shrink_to_fit_target_duration() -> None:
    cfg = TimingConfig(target_duration_s=15, color_change_s=3.5)  # 10 s left -> 4 s for changes
    with pytest.warns(UserWarning, match="shortened"):
        tl = build_timeline(200, cfg, 10, changes=[40, 80, 120, 160])
    assert all(h.seconds == pytest.approx(1.0) for h in tl.holds)
    with pytest.raises(ValueError, match="outside"):
        build_timeline(200, TimingConfig(), 10, changes=[200])


# ---------------------------------------------------------------- overlay


def test_overlay_counter_uses_line_pairs_and_colour_swatch() -> None:
    from stringart.config import OverlayConfig

    pairs = np.array([[1, 20], [5, 30], [7, 9]])
    ov = Overlay(
        OverlayConfig(
            counter=True, counter_size_px=20, counter_format="{step}/{total}: {pin_from}->{pin_to}",
            margin_px=4,
        ),
        200, 80, np.array([1]), pairs, ["#000000", "#c8102e", "#c8102e"],
    )  # fmt: skip
    assert ov.total == 3 and ov.counter_text(1).endswith("5->30")
    frame = np.full((80, 200, 4), 255, np.uint8)
    ov.apply(frame, 0.0, 1)
    reds = (frame[..., 0] > 150) & (frame[..., 1] < 80) & (frame[..., 2] < 80)
    assert reds.sum() > 10


# ---------------------------------------------------------------- v2 file -> render setup


def _v2_file(tmp: Path) -> Path:
    first = PinNumbering().first_index
    doc = SequenceFile(
        version=2,
        created_at=datetime.now().astimezone(),
        board=BoardInfo(diameter_mm=500, num_pins=N, pin_numbering=PinNumbering()),
        thread=ThreadInfo(width_mm=0.15, opacity=OPACITY, background=FACE),
        algorithm=AlgorithmInfo(name="multicolor", version="1.0", params={"resolution": R}),
        stats=StatsInfo(num_lines=sum(len(q) - 1 for q, _ in THREADS), thread_length_m=1.0, elapsed_s=0.0),
        threads=[ThreadPath(color=c, sequence=indices_to_labels(q, N, first)) for q, c in THREADS],
        order=[OrderPart(thread=k, start=a, end=b) for k, a, b in PARTS],
    )
    return write_sequence_json(doc, tmp / "mc.stringart.json")


def test_build_render_v2_with_part_hands(tmp_path: Path) -> None:
    path = _v2_file(tmp_path)
    timing = {"target_duration_s": 40, "intro_s": 1.0, "outro_s": 3.0, "color_change_s": 3.0}
    scene = _scene(hands={"enabled": True}, timing=timing | {"speed_profile": "constant"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rs = build_render(path, scene)
    assert isinstance(rs.canvas, ColorThreadCanvas) and isinstance(rs.hands, PartHands)
    tl, hands, cv = rs.timeline, rs.hands, rs.canvas
    assert len(hands.animators) == len(PARTS)
    assert len({id(a.rig.sprites) for a in hands.animators}) == 1  # sprites loaded once
    changes = [h for h in tl.holds if h.kind == "change"]
    assert [h.after_lines for h in changes] == [int(x) for x in cv.part_start[1:-1]]
    for p, h in enumerate(changes):
        assert hands.active(h.start_s + 0.2) == p  # tying off the old thread
        assert hands.active(h.start_s + h.seconds - 0.2) == p + 1  # tying the new one on
    assert hands.active(tl.duration_s + 1) == len(PARTS) - 1
    # mid change: the old hand has left (clean frames), the new one is not yet strung
    h = changes[0]
    mid = h.start_s + 0.45 * h.seconds - 0.05
    assert hands.animators[0].exit_progress(mid) == pytest.approx(1.0)


def test_v1_render_setup_unchanged(tmp_path: Path) -> None:
    doc = json.loads(_v2_file(tmp_path).read_text(encoding="utf-8"))
    seq = doc["threads"][0]["sequence"]
    doc.update(version=1, sequence=seq)
    doc["thread"]["color"] = "#1d2433"
    doc["stats"]["num_lines"] = len(seq) - 1
    doc.pop("threads")
    doc.pop("order")
    p = tmp_path / "v1.stringart.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    rs = build_render(p, _scene(hands={"enabled": False}))
    assert type(rs.canvas) is ThreadCanvas and rs.hands is None
    assert not [h for h in rs.timeline.holds if h.kind == "change"]


@pytest.mark.slow
def test_video_last_frame_matches_colour_preview(tmp_path: Path) -> None:
    import subprocess

    from stringart.render import render_video
    from stringart.render.encoder import find_ffmpeg

    path = _v2_file(tmp_path)
    scene = _scene(
        output={"width": 320, "height": 300, "fps": 10, "crf": 12},
        hands={"enabled": False},
        thread={"tangent_offset": False, "jitter": 0, "opacity_jitter": 0, "fresh_vibration": False},
        timing={"target_duration_s": 12, "intro_s": 0.5, "outro_s": 1.0, "color_change_s": 0.5},
    )
    out = render_video(path, scene, tmp_path / "v.mp4")
    rs = build_render(path, scene)
    cv = rs.canvas
    n = out.timeline.n_frames
    vf = f"select=eq(n\\,{n - 1}),scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int"
    raw = subprocess.run(
        [find_ffmpeg(), "-v", "error", "-i", str(out.video), "-vf", vf, "-frames:v", "1", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    last = np.frombuffer(raw, np.uint8).reshape(out.height, out.width, 3)
    s = cv.size
    region = last[cv.y0 : cv.y0 + s, cv.x0 : cv.x0 + s].astype(np.float64) / 255
    preview = _preview(cv).astype(np.float64) / 255
    inside = _inside(cv)
    assert float(np.mean((region[inside] - preview[inside]) ** 2)) < 1e-3  # incl. H.264 + yuv420p loss
