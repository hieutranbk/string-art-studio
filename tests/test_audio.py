"""Task 4.3: soundtrack (pin tick SFX + background music) muxed into the video."""

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from stringart.cli import app
from stringart.config import AudioConfig, GeneratorConfig, TimingConfig, load_scene_config
from stringart.generator import generate_from_image
from stringart.render.audio import (
    db_to_gain,
    hook_times,
    local_rate,
    mux_command,
    sfx_track,
    synth_tick,
    write_wav,
)
from stringart.render.encoder import find_ffmpeg, write_solid_video
from stringart.render.timeline import build_timeline

SR = 16000
ROOT = Path(__file__).resolve().parents[1]


def cfg(**kw) -> AudioConfig:
    return AudioConfig(enabled=True, sample_rate=SR, **kw)


def onsets(track: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Sample indices where the signal first rises above `threshold` after 20 ms of quiet."""
    loud = np.flatnonzero(np.abs(track) > threshold)
    if loud.size == 0:
        return loud
    gap = int(0.02 * SR)
    return loud[np.r_[True, np.diff(loud) > gap]]


def test_tick_is_short_normalised_and_deterministic():
    a, b = synth_tick(SR, 3), synth_tick(SR, 3)
    assert a.dtype == np.float32 and np.array_equal(a, b)
    assert abs(float(np.abs(a).max()) - 1.0) < 1e-6
    assert a.size == int(0.045 * SR)
    assert abs(a[0]) < 0.05  # soft attack, no click


def test_sparse_hooks_give_one_tick_each_at_the_right_time():
    times = np.array([0.5, 1.0, 1.7, 2.25])
    track = sfx_track(times, 3.0, cfg(sfx_gain_db=0.0))
    assert track.size == 3 * SR
    found = onsets(track) / SR
    assert found.size == times.size
    assert np.allclose(found, times, atol=0.003)
    # silence elsewhere
    assert np.abs(track[: int(0.45 * SR)]).max() == 0


def test_pitch_jitter_and_seed():
    times = np.arange(0.2, 2.0, 0.3)
    a = sfx_track(times, 2.0, cfg(seed=1))
    assert np.array_equal(a, sfx_track(times, 2.0, cfg(seed=1)))
    assert not np.array_equal(a, sfx_track(times, 2.0, cfg(seed=2)))
    flat = sfx_track(times, 2.0, cfg(seed=1, pitch_jitter=0.0))
    i = int(times[0] * SR)
    # without jitter every tick has the same length; with jitter lengths differ (pitch shift)
    lens = [np.count_nonzero(np.abs(flat[int(t * SR) : int(t * SR) + 2000]) > 1e-4) for t in times]
    assert max(lens) - min(lens) <= 2
    assert not np.array_equal(a[i : i + 700], flat[i : i + 700])


def test_fast_hooks_thin_out_and_turn_into_rustle():
    slow = np.arange(0.1, 1.0, 0.25)  # 4 / s: ticks only
    fast = np.arange(1.0, 3.0, 1 / 120)  # 120 / s: thinned ticks + rustle
    c = cfg(max_ticks_per_s=12, sfx_gain_db=0.0, rustle_gain_db=-20.0)
    track = sfx_track(np.r_[slow, fast], 3.0, c)
    rate = local_rate(fast, fast[40:-40])  # away from the edges of the burst
    assert np.allclose(rate, 120, rtol=0.05)
    # continuous energy in the fast part (rustle), none between the slow ticks
    win = int(0.05 * SR)
    fast_rms = [np.sqrt(np.mean(track[i : i + win] ** 2)) for i in range(int(1.5 * SR), int(2.5 * SR), win)]
    assert min(fast_rms) > 0.5 * db_to_gain(-20.0) * 0.1
    assert np.abs(track[int(0.2 * SR) : int(0.34 * SR)]).max() == 0  # gap between slow ticks
    assert np.abs(track).max() <= 0.9  # limited


def test_hook_times_follow_the_timeline():
    tl = build_timeline(40, TimingConfig(mode="target_duration", target_duration_s=6.0), 30)
    t = hook_times(tl)
    assert t.size == 40 and np.all(np.diff(t) > 0)
    assert tl.intro_s < t[0] and t[-1] <= tl.draw_end_s + 1e-9


def test_mux_command_inputs_and_filters(tmp_path):
    c = cfg(music=tmp_path / "m.mp3", music_gain_db=-12, music_fade_out_s=2)
    cmd = mux_command("ffmpeg", Path("v.mp4"), Path("o.mp4"), 10.0, c, Path("s.wav"), c.music)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert cmd[cmd.index("-stream_loop") + 1] == "-1"
    assert "volume=-12dB" in graph and "afade=t=out:st=8.000:d=2.000" in graph and "amix=inputs=2" in graph
    assert cmd[cmd.index("-c:v") + 1] == "copy" and cmd[cmd.index("-t") + 1] == "10.000"
    only_sfx = mux_command("ffmpeg", Path("v.mp4"), Path("o.mp4"), 4.0, cfg(), Path("s.wav"), None)
    assert "amix" not in only_sfx[only_sfx.index("-filter_complex") + 1]
    no_loop = cfg(music=Path("m.mp3"), music_loop=False)
    assert "-stream_loop" not in mux_command(
        "ffmpeg", Path("v"), Path("o"), 4.0, no_loop, None, no_loop.music
    )


def test_scene_presets_and_cli_overrides():
    for name in ("topdown_wood_vertical", "topdown_wood_landscape", "horizontal_wood", "tilted_wood_34"):
        a = load_scene_config(ROOT / "configs" / "scene" / f"{name}.yaml").audio
        assert a.enabled and a.sfx and a.music is None
    assert not load_scene_config(ROOT / "configs" / "scene" / "minimal_bg.yaml").audio.enabled


def test_ui_audio_choice(tmp_path):
    from stringart.ui import logic

    cfg0 = logic.scene_config("minimal_bg")
    assert logic.AudioChoice.from_scene(cfg0) == logic.AudioChoice(False, None, -14.0)
    music = tmp_path / "song.mp3"
    music.write_bytes(b"")
    on = logic.scene_config("minimal_bg", audio=logic.AudioChoice(False, str(music), -20))
    assert on.audio.enabled and on.audio.music == music and on.audio.music_gain_db == -20  # music turns it on
    off = logic.scene_config("topdown_wood_vertical", audio=logic.AudioChoice(False, None, None))
    assert not off.audio.enabled
    saved = logic.save_scene_preset("audio_test", on, directory=tmp_path)
    assert load_scene_config(saved).audio.music is None  # temp upload not kept in the preset
    assert load_scene_config(saved).audio.enabled


# ---------------------------------------------------------------- slow (ffmpeg)


def _kinds(path: Path) -> list[str]:
    """Stream types of a media file, parsed from `ffmpeg -i` (the bundled ffmpeg has no ffprobe)."""
    err = subprocess.run(
        [find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True
    ).stderr.decode()
    return sorted(m.lower() for m in re.findall(r"Stream #\d+:\d+.*?: (Video|Audio)", err))


def _decode(path: Path) -> np.ndarray:
    out = subprocess.run(
        [find_ffmpeg(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(out.stdout, dtype=np.float32)


@pytest.mark.slow
def test_add_audio_muxes_sfx_and_music(tmp_path):
    from stringart.render.audio import add_audio

    video = write_solid_video(tmp_path / "v.mp4", (200, 190, 180), 4.0, 160, 120, 20)
    music = write_wav(
        tmp_path / "m.wav", 0.5 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR), SR
    )  # 1 s, looped
    tl = build_timeline(30, TimingConfig(mode="target_duration", target_duration_s=4.0, intro_s=0.5), 20)
    add_audio(video, tl, cfg(music=music, music_fade_in_s=0.0, music_fade_out_s=0.5))
    assert _kinds(video) == ["audio", "video"]
    audio = _decode(video)
    assert abs(audio.size / SR - tl.duration_s) < 0.1
    # music keeps playing over the whole video (looped), fades out at the end
    mid = audio[int(2.0 * SR) : int(2.5 * SR)]
    assert np.sqrt(np.mean(mid**2)) > 0.02
    assert np.abs(audio[-int(0.02 * SR) :]).max() < 0.05


@pytest.mark.slow
def test_cli_render_with_audio(tmp_path):
    yy, xx = np.mgrid[0:80, 0:80]
    gray = (255 * np.clip(np.hypot(xx - 40, yy - 36) / 40, 0, 1)).astype(np.uint8)
    img = tmp_path / "blob.png"
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(img)
    gcfg = GeneratorConfig(num_pins=48, resolution=64, min_distance=6, max_lines=60,
                           preprocess={"auto_crop": "center", "face_importance": False})  # fmt: skip
    seq = generate_from_image(img, gcfg, tmp_path).paths.json
    scene = tmp_path / "s.yaml"
    scene.write_text(
        "output: { width: 160, height: 120, fps: 15 }\n"
        "board: { diameter_px: 110, center: [80, 60], rim_width_px: 6 }\n"
        "pins: { radius_px: 1.0, inset_px: 2, labels_every: 0 }\n"
        "timing: { intro_s: 0.3, outro_s: 0.3, target_duration_s: 3 }\n",
        encoding="utf-8",
    )
    out = tmp_path / "a.mp4"
    res = CliRunner().invoke(app, ["render", str(seq), "-s", str(scene), "-o", str(out), "--audio", "-q"])
    assert res.exit_code == 0, res.output
    assert _kinds(out) == ["audio", "video"]
    audio = _decode(out)
    assert np.abs(audio).max() > 0.05  # ticks are audible
    res = CliRunner().invoke(app, ["render", str(seq), "-s", str(scene), "-o", str(out), "-q"])
    assert res.exit_code == 0 and _kinds(out) == ["video"]
