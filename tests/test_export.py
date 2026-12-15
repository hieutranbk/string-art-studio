import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from stringart.config import GeneratorConfig
from stringart.generator.darkness import render_brightness
from stringart.generator.export import (
    SequenceFile,
    build_sequence_file,
    export_all,
    file_sha1,
    load_sequence_file,
    render_preview,
)
from stringart.generator.greedy import contact_radius, solve_greedy
from stringart.generator.preprocess import preprocess
from stringart.geometry.pins import pin_positions_for_image

R = 64


@pytest.fixture
def solved(tmp_path: Path) -> tuple[GeneratorConfig, object, object, Path, np.ndarray]:
    yy, xx = np.mgrid[0:90, 0:120]
    gray = (255 * np.clip(np.hypot(xx - 50, yy - 40) / 60, 0, 1)).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    src = tmp_path / "src.png"
    Image.fromarray(rgb).save(src)
    cfg = GeneratorConfig(num_pins=48, resolution=R, min_distance=6, max_lines=120, recent_pins_window=3)
    target = preprocess(src, cfg)
    return cfg, target, solve_greedy(target, cfg), src, rgb


def test_export_all_writes_valid_files(solved: tuple, tmp_path: Path) -> None:
    cfg, target, result, src, rgb = solved
    out = tmp_path / "out"
    paths = export_all(out, "demo", cfg, target, result, src, rgb, preview_size=256)

    raw = json.loads(paths.json.read_text(encoding="utf-8"))
    assert list(raw) == [
        "format", "version", "created_at", "source_image", "board", "thread", "algorithm", "stats", "sequence"
    ]  # fmt: skip
    assert raw["format"] == "stringart-sequence" and raw["version"] == 1
    assert raw["board"]["pin_numbering"] == {"start_angle_deg": 270.0, "direction": "ccw", "first_index": 1}
    assert raw["thread"]["opacity"] == pytest.approx(46 / 255, abs=1e-6)
    assert raw["source_image"] == {"file": "src.png", "sha1": file_sha1(src), "crop": [15, 0, 90]}
    for key in ("num_lines", "thread_length_m", "mse", "ssim", "elapsed_s"):
        assert key in raw["stats"]
    assert raw["stats"]["num_lines"] == len(raw["sequence"]) - 1 == result.num_lines
    assert raw["sequence"] == [p + 1 for p in result.sequence]  # 1-based on disk

    doc = load_sequence_file(paths.json)
    np.testing.assert_array_equal(doc.indices(), result.sequence)

    lines = paths.txt.read_text(encoding="utf-8").split()
    assert [int(x) for x in lines] == raw["sequence"]

    assert Image.open(paths.preview).size == (256, 256)
    assert Image.open(paths.compare).size == (4 * 512, 512)


def test_schema_rejects_inconsistent_documents(solved: tuple) -> None:
    cfg, target, result, src, _ = solved
    doc = build_sequence_file(cfg, result, None, src, target.crop)
    data = json.loads(doc.model_dump_json())
    for mutate in (
        lambda d: d.update(sequence=d["sequence"] + [d["sequence"][-1]]),  # count mismatch / repeat
        lambda d: d["sequence"].__setitem__(1, 0),  # 0 is not a valid 1-based label
        lambda d: d.update(format="other"),
        lambda d: d.update(extra_key=1),
        lambda d: d["thread"].update(color="blue"),
    ):
        bad = json.loads(json.dumps(data))
        mutate(bad)
        with pytest.raises(ValidationError):
            SequenceFile.model_validate(bad)


def test_preview_matches_model_at_working_resolution(solved: tuple) -> None:
    cfg, _, result, _, _ = solved
    numbering = cfg.board.pin_numbering
    r = contact_radius(cfg)
    assert r > 0  # default pin_contact: tangent
    rgb = render_preview(
        result.sequence, cfg.num_pins, numbering, cfg.thread_opacity, R, "#000000", "#ffffff", R, r
    )
    b = render_brightness(
        pin_positions_for_image(cfg.num_pins, R, numbering), result.sequence, R, cfg.thread_opacity, r
    )
    np.testing.assert_allclose(b, result.brightness)
    from stringart.generator.darkness import linear_to_srgb

    np.testing.assert_allclose(rgb[..., 0] / 255.0, linear_to_srgb(b), atol=1 / 255 + 1e-6)


def test_preview_darkness_is_resolution_independent(solved: tuple) -> None:
    cfg, _, result, _, _ = solved
    args = (
        result.sequence,
        cfg.num_pins,
        cfg.board.pin_numbering,
        cfg.thread_opacity,
        R,
        "#000000",
        "#ffffff",
    )
    small = render_preview(*args, size=R).astype(np.float64)
    big = render_preview(*args, size=4 * R).astype(np.float64)
    # same mean linear darkness (in sRGB the mean differs slightly; compare in linear light)
    from stringart.generator.darkness import srgb_to_linear

    lin_small = srgb_to_linear(small[..., 0] / 255).mean()
    lin_big = srgb_to_linear(big[..., 0] / 255).mean()
    assert lin_big == pytest.approx(lin_small, rel=0.03)
