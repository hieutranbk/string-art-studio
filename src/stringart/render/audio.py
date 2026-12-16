"""Soundtrack of a making-of video: pin "tick" SFX + background music, muxed by ffmpeg.

Spec: docs/04 §8.1. Roadmap task 4.3.

- One soft tick each time the thread is hooked on a pin (`Timeline.line_end`), pitch jittered
  (default ±10 %). The tick is synthesised (no asset needed) or read from `audio.tick_file`.
- When the hooks come faster than `max_ticks_per_s`, ticks are thinned to that rate and a
  continuous thread rustle (band-passed noise) fades in with the excess rate.
- Background music from a user file: looped / cut to the video, gain, fade in / out.
- `add_audio` writes the SFX track as a WAV, mixes it with the music in ffmpeg and muxes AAC into
  the MP4 (video stream copied, not re-encoded).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from stringart.config import AudioConfig
from stringart.render.encoder import EncoderError, find_ffmpeg
from stringart.render.timeline import Timeline

TICK_S = 0.045
RATE_WINDOW_S = 0.5  # local hook rate = hooks within ±RATE_WINDOW_S / 2
ENVELOPE_STEP_S = 0.01
RUSTLE_BAND_HZ = (900.0, 6000.0)
PEAK = 0.89  # soft limit of the SFX mix (about -1 dBFS)


def db_to_gain(db: float) -> float:
    """dB -> linear amplitude."""
    return float(10.0 ** (db / 20.0))


def _band(lo: float, hi: float, sample_rate: int) -> np.ndarray:
    """2nd-order band-pass (SOS); the upper edge is kept below Nyquist."""
    return butter(2, [lo, min(hi, 0.45 * sample_rate)], btype="band", fs=sample_rate, output="sos")


def synth_tick(sample_rate: int, seed: int = 0) -> np.ndarray:
    """A short soft "tick" of thread on a nail (mono float32, peak 1): a damped 2.6 kHz + 4.1 kHz
    ping over a filtered noise click and a faint low knock."""
    rng = np.random.default_rng(seed)
    n = int(TICK_S * sample_rate)
    t = np.arange(n) / sample_rate
    ping = 0.55 * np.sin(2 * np.pi * 2600 * t) * np.exp(-t / 0.006)
    ping += 0.3 * np.sin(2 * np.pi * 4100 * t + 0.7) * np.exp(-t / 0.004)
    click = rng.standard_normal(n) * np.exp(-t / 0.0015)
    click = sosfilt(_band(1500.0, 9000.0, sample_rate), click)
    knock = 0.25 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.012)
    tick = ping + 0.8 * click / max(np.abs(click).max(), 1e-9) + knock
    attack = np.minimum(1.0, t / 0.0008)  # no click from a hard onset
    tick *= attack
    return (tick / np.abs(tick).max()).astype(np.float32)


def decode_audio(path: Path, sample_rate: int) -> np.ndarray:
    """Any audio file -> mono float32 at `sample_rate` (decoded by ffmpeg)."""
    cmd = [
        find_ffmpeg(),
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise EncoderError(f"cannot read audio {path}: {proc.stderr.decode(errors='replace')[-500:]}")
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    if data.size == 0:
        raise EncoderError(f"audio file {path} has no samples")
    return data / max(float(np.abs(data).max()), 1e-9)


def hook_times(timeline: Timeline) -> np.ndarray:
    """Video times (s) when the thread is hooked on a pin: the end of every line."""
    return np.asarray(timeline.line_end, dtype=np.float64)


def local_rate(times: np.ndarray, at: np.ndarray, window: float = RATE_WINDOW_S) -> np.ndarray:
    """Hooks per second around each time in `at` (count within ±window/2, divided by window)."""
    times = np.sort(times)
    lo = np.searchsorted(times, at - window / 2, side="left")
    hi = np.searchsorted(times, at + window / 2, side="right")
    return (hi - lo) / window


def _pitched(tick: np.ndarray, factor: float) -> np.ndarray:
    """Resample `tick` so it plays `factor` times higher (and shorter)."""
    n = max(2, int(round(tick.size / factor)))
    return np.interp(np.arange(n) * factor, np.arange(tick.size), tick).astype(np.float32)


def sfx_track(
    times: np.ndarray,
    duration_s: float,
    cfg: AudioConfig,
    tick: np.ndarray | None = None,
) -> np.ndarray:
    """Mono float32 SFX track of `duration_s` with a tick at every hook time (docs/04 §8.1).

    Hooks faster than `cfg.max_ticks_per_s` keep a tick with probability max_rate / rate, and a
    rustle fades in with gain min(1, (rate - max_rate) / max_rate)."""
    sr = cfg.sample_rate
    n = int(round(duration_s * sr))
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or times.size == 0:
        return out
    rng = np.random.default_rng(cfg.seed)
    tick = synth_tick(sr, cfg.seed) if tick is None else tick
    times = np.sort(times[(times >= 0) & (times < duration_s)])
    rate = local_rate(times, times)
    keep = rng.random(times.size) < np.minimum(1.0, cfg.max_ticks_per_s / np.maximum(rate, 1e-9))
    gain = db_to_gain(cfg.sfx_gain_db)
    for t in times[keep]:
        factor = 1.0 + rng.uniform(-cfg.pitch_jitter, cfg.pitch_jitter)
        snd = _pitched(tick, factor) * (gain * rng.uniform(0.75, 1.0))
        i = int(t * sr)
        j = min(n, i + snd.size)
        out[i:j] += snd[: j - i]
    # rustle where the hook rate exceeds the tick rate
    grid = np.arange(0.0, duration_s, ENVELOPE_STEP_S)
    env = np.clip((local_rate(times, grid) - cfg.max_ticks_per_s) / cfg.max_ticks_per_s, 0.0, 1.0)
    if env.max() > 0:
        k = max(1, int(0.2 / ENVELOPE_STEP_S))  # smooth over 0.2 s
        env = np.convolve(env, np.ones(k) / k, mode="same")
        noise = rng.standard_normal(n)
        noise = sosfilt(_band(*RUSTLE_BAND_HZ, sr), noise)
        noise /= max(float(np.abs(noise).max()), 1e-9)
        env_s = np.interp(np.arange(n) / sr, grid, env)
        out += (noise * env_s * db_to_gain(cfg.rustle_gain_db)).astype(np.float32)
    peak = float(np.abs(out).max())
    if peak > PEAK:  # soft limiter: tanh keeps dense passages from clipping
        out = (PEAK * np.tanh(out / PEAK)).astype(np.float32)
    return out


def write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Mono float samples in [-1, 1] -> 16-bit PCM WAV."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return Path(path)


def mux_command(
    ffmpeg: str,
    video: Path,
    out: Path,
    duration_s: float,
    cfg: AudioConfig,
    sfx_wav: Path | None,
    music: Path | None,
) -> list[str]:
    """ffmpeg command: copy the video stream, mix SFX + music into one AAC stereo stream."""
    cmd = [ffmpeg, "-y", "-v", "error", "-i", str(video)]
    chains: list[str] = []
    labels: list[str] = []
    idx = 1
    if sfx_wav is not None:
        cmd += ["-i", str(sfx_wav)]
        chains.append(f"[{idx}:a]aformat=channel_layouts=stereo,apad[sfx]")
        labels.append("[sfx]")
        idx += 1
    if music is not None:
        if cfg.music_loop:
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", str(music)]
        d = duration_s
        fade_out = min(cfg.music_fade_out_s, d / 2)
        chain = (
            f"[{idx}:a]aformat=sample_rates={cfg.sample_rate}:channel_layouts=stereo,"
            f"volume={cfg.music_gain_db:g}dB,atrim=0:{d:.3f},asetpts=N/SR/TB"
        )
        if cfg.music_fade_in_s > 0:
            chain += f",afade=t=in:st=0:d={min(cfg.music_fade_in_s, d / 2):.3f}"
        if fade_out > 0:
            chain += f",afade=t=out:st={d - fade_out:.3f}:d={fade_out:.3f}"
        chains.append(chain + ",apad[mus]")
        labels.append("[mus]")
    if len(labels) == 2:
        chains.append(
            f"{''.join(labels)}amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
        )
    else:
        chains.append(f"{labels[0]}anull[aout]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "0:v:0", "-map", "[aout]"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", f"{cfg.bitrate_kbps}k", "-ar", str(cfg.sample_rate)]
    cmd += ["-t", f"{duration_s:.3f}", "-movflags", "+faststart", str(out)]
    return cmd


def add_audio(video: Path, timeline: Timeline, cfg: AudioConfig) -> Path:
    """Mux the soundtrack into `video` in place (no-op when disabled or nothing to play)."""
    video = Path(video)
    music = Path(cfg.music) if cfg.music is not None else None
    if music is not None and not music.is_file():
        raise EncoderError(f"music file not found: {music}")
    if not cfg.enabled or (not cfg.sfx and music is None):
        return video
    duration = timeline.duration_s
    ffmpeg = find_ffmpeg()
    with tempfile.TemporaryDirectory(dir=video.parent, prefix=".audio_") as tmp:
        sfx_wav = None
        if cfg.sfx:
            tick = decode_audio(Path(cfg.tick_file), cfg.sample_rate) if cfg.tick_file else None
            track = sfx_track(hook_times(timeline), duration, cfg, tick)
            sfx_wav = write_wav(Path(tmp) / "sfx.wav", track, cfg.sample_rate)
        out = Path(tmp) / f"muxed{video.suffix}"
        proc = subprocess.run(
            mux_command(ffmpeg, video, out, duration, cfg, sfx_wav, music), capture_output=True, check=False
        )
        if proc.returncode != 0:
            raise EncoderError(f"ffmpeg audio mux failed: {proc.stderr.decode(errors='replace')[-1500:]}")
        os.replace(out, video)
    return video
