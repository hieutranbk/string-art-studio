"""Pipe RGBA frames to ffmpeg (H.264 yuv420p). Spec: docs/04 §9. Roadmap task 2.1.

    with VideoEncoder(Path("out.mp4"), 1080, 1920, fps=30) as enc:
        for frame in frames:          # uint8 (H, W, 4) RGBA
            enc.write(frame)

Color: frames are sRGB. The RGB -> YUV conversion uses the BT.709 matrix (limited range) and the
stream is tagged BT.709, which is what players assume for HD video; ffmpeg's untagged default
(BT.601) would shift colors such as the navy thread.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Literal

import numpy as np

InputPixFmt = Literal["rgba", "rgb24"]
_CHANNELS = {"rgba": 4, "rgb24": 3}
STDERR_TAIL = 2000

COLOR_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
)
"""RGB -> YUV with the BT.709 matrix, then tag matrix/primaries/transfer (scale alone tags the matrix only).
Round trip error measured <= 1/255 per channel with an accurate decoder."""
COLOR_ARGS = ["-vf", COLOR_FILTER]


class EncoderError(RuntimeError):
    """ffmpeg could not be started, failed while encoding, or got an invalid frame."""


def find_ffmpeg() -> str:
    """ffmpeg executable: $STRINGART_FFMPEG, then PATH, then the imageio-ffmpeg bundled binary."""
    env = os.environ.get("STRINGART_FFMPEG")
    if env:
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as err:  # pragma: no cover - depends on the environment
        raise EncoderError(
            "ffmpeg not found: install it (docs/06 §1) or `pip install imageio-ffmpeg`"
        ) from err


class VideoEncoder:
    """Context manager streaming raw frames to an ffmpeg subprocess (docs/04 §9)."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: float = 30.0,
        crf: int = 19,
        preset: str = "veryfast",
        codec: str = "libx264",
        input_pix_fmt: InputPixFmt = "rgba",
        extra_args: Sequence[str] = (),
        ffmpeg: str | None = None,
    ) -> None:
        if width <= 0 or height <= 0 or width % 2 or height % 2:
            raise ValueError(f"width and height must be positive and even (yuv420p), got {width}x{height}")
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if not 0 <= crf <= 51:
            raise ValueError(f"crf must be in [0, 51], got {crf}")
        if input_pix_fmt not in _CHANNELS:
            raise ValueError(f"input_pix_fmt must be one of {list(_CHANNELS)}, got {input_pix_fmt!r}")
        self.path = Path(path)
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.channels = _CHANNELS[input_pix_fmt]
        self.frames_written = 0
        self.cmd = [
            ffmpeg or find_ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            input_pix_fmt,
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            codec,
            "-preset",
            preset,
            "-crf",
            str(crf),
            *COLOR_ARGS,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            *extra_args,
            str(self.path),
        ]
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr: IO[bytes] | None = None

    # ------------------------------------------------------------ lifecycle

    def open(self) -> VideoEncoder:
        """Start ffmpeg (called by __enter__)."""
        if self._proc is not None:
            raise EncoderError("encoder already opened")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr
            )
        except OSError as err:
            self._stderr.close()
            raise EncoderError(f"cannot start ffmpeg ({self.cmd[0]}): {err}") from err
        return self

    def write(self, frame: np.ndarray) -> None:
        """Append one uint8 frame of shape (height, width, channels)."""
        if self._proc is None or self._proc.stdin is None:
            raise EncoderError("encoder is not open")
        expected = (self.height, self.width, self.channels)
        if frame.shape != expected or frame.dtype != np.uint8:
            raise EncoderError(f"frame must be uint8 {expected}, got {frame.dtype} {frame.shape}")
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).data)
        except (BrokenPipeError, OSError) as err:
            self._proc.wait()
            raise EncoderError(f"ffmpeg stopped while encoding: {self._stderr_tail()}") from err
        self.frames_written += 1

    def close(self) -> Path:
        """Flush, wait for ffmpeg and check its exit code; returns the output path."""
        if self._proc is None:
            raise EncoderError("encoder is not open")
        proc, self._proc = self._proc, None
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            code = proc.wait()
            if code != 0:
                raise EncoderError(f"ffmpeg exited with code {code}: {self._stderr_tail()}")
        finally:
            self._close_stderr()
        return self.path

    def abort(self) -> None:
        """Kill ffmpeg and delete the partial output file."""
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.kill()
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            proc.wait()
        self._close_stderr()
        self.path.unlink(missing_ok=True)

    def __enter__(self) -> VideoEncoder:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

    # ------------------------------------------------------------ helpers

    def _stderr_tail(self) -> str:
        if self._stderr is None:
            return ""
        self._stderr.seek(0)
        text = self._stderr.read().decode("utf-8", errors="replace").strip()
        return text[-STDERR_TAIL:] or "(no ffmpeg output)"

    def _close_stderr(self) -> None:
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None


def write_solid_video(
    path: Path,
    rgb: tuple[int, int, int],
    seconds: float,
    width: int = 1080,
    height: int = 1920,
    fps: float = 30.0,
    crf: int = 19,
) -> Path:
    """Encode a single-color clip (smoke test / roadmap 2.1 acceptance)."""
    frame = np.empty((height, width, 4), dtype=np.uint8)
    frame[..., :3] = rgb
    frame[..., 3] = 255
    with VideoEncoder(path, width, height, fps=fps, crf=crf) as enc:
        for _ in range(round(seconds * fps)):
            enc.write(frame)
    return path
