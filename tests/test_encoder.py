import subprocess
from pathlib import Path

import numpy as np
import pytest

from stringart.render.encoder import EncoderError, VideoEncoder, find_ffmpeg, write_solid_video

NAVY = (0x1D, 0x24, 0x33)


def _decode(path: Path, width: int, height: int) -> np.ndarray:
    """All frames as uint8 (N, H, W, 3), decoded with BT.709 and accurate rounding."""
    vf = "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int"
    raw = subprocess.run(
        [
            find_ffmpeg(),
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def _stream_info(path: Path) -> str:
    err = subprocess.run(
        [find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True
    ).stderr
    return next(line for line in err.splitlines() if "Video:" in line)


def test_find_ffmpeg_runs() -> None:
    exe = find_ffmpeg()
    out = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, text=True, check=True).stdout
    assert out.startswith("ffmpeg version")


def test_find_ffmpeg_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRINGART_FFMPEG", "C:/custom/ffmpeg.exe")
    assert find_ffmpeg() == "C:/custom/ffmpeg.exe"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"width": 1081, "height": 1920}, "even"),
        ({"width": 0, "height": 10}, "even"),
        ({"fps": 0}, "fps"),
        ({"crf": 60}, "crf"),
        ({"input_pix_fmt": "bgr"}, "input_pix_fmt"),
    ],
)
def test_invalid_arguments(tmp_path: Path, kwargs: dict, match: str) -> None:
    args = {"width": 64, "height": 32} | kwargs
    with pytest.raises(ValueError, match=match):
        VideoEncoder(tmp_path / "x.mp4", **args)


def test_write_requires_open(tmp_path: Path) -> None:
    enc = VideoEncoder(tmp_path / "x.mp4", 16, 16)
    with pytest.raises(EncoderError, match="not open"):
        enc.write(np.zeros((16, 16, 4), np.uint8))


def test_missing_ffmpeg_binary(tmp_path: Path) -> None:
    enc = VideoEncoder(tmp_path / "x.mp4", 16, 16, ffmpeg=str(tmp_path / "no-ffmpeg.exe"))
    with pytest.raises(EncoderError, match="cannot start ffmpeg"):
        enc.open()


@pytest.mark.slow
def test_solid_color_3s_video(tmp_path: Path) -> None:
    w, h = 320, 568
    path = write_solid_video(tmp_path / "sub" / "navy.mp4", NAVY, 3.0, w, h, fps=30)
    frames = _decode(path, w, h)
    assert frames.shape == (90, h, w, 3)
    assert np.abs(frames.astype(int) - np.array(NAVY)).max() <= 2
    info = _stream_info(path)
    assert "h264" in info and "yuv420p(tv, bt709, progressive)" in info and f"{w}x{h}" in info


@pytest.mark.slow
def test_rgb24_input_and_content_order(tmp_path: Path) -> None:
    w, h = 64, 48
    path = tmp_path / "ramp.mp4"
    with VideoEncoder(path, w, h, fps=10, crf=0, input_pix_fmt="rgb24") as enc:
        for v in (0, 128, 255):
            enc.write(np.full((h, w, 3), v, np.uint8))
        assert enc.frames_written == 3
    frames = _decode(path, w, h)
    assert [int(round(f.mean())) for f in frames] == [0, 128, 255]


@pytest.mark.slow
def test_bad_frame_aborts_and_removes_partial_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.mp4"
    with pytest.raises(EncoderError, match="frame must be uint8"):
        with VideoEncoder(path, 32, 32) as enc:
            enc.write(np.zeros((32, 32, 4), np.uint8))
            enc.write(np.zeros((32, 30, 4), np.uint8))
    assert not path.exists()


@pytest.mark.slow
def test_ffmpeg_failure_is_reported(tmp_path: Path) -> None:
    enc = VideoEncoder(tmp_path / "x.mp4", 32, 32, codec="no_such_codec")
    with pytest.raises(EncoderError, match="(?i)ffmpeg (exited|stopped)[\\s\\S]*no_such_codec"):
        with enc:
            for _ in range(200):
                enc.write(np.zeros((32, 32, 4), np.uint8))
