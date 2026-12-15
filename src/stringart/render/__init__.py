"""Simulator: *.stringart.json -> making-of video (docs/04).

`render_video` runs the Level 1 pipeline (static scene, accumulated threads, timeline, ffmpeg); it is
shared by the CLI (task 2.5) and the UI (task 4.1).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from stringart.config import SceneConfig
    from stringart.render.camera import CameraRig
    from stringart.render.canvas import ThreadCanvas
    from stringart.render.hand import HandAnimator
    from stringart.render.timeline import Timeline
    from stringart.render.view import TiltView

PREVIEW_SCALE = 0.5
PREVIEW_FPS = 15.0


@dataclass(frozen=True)
class RenderOutput:
    """Files written by `render_video` and render statistics."""

    video: Path
    thumbnail: Path
    markers: Path
    timeline: Timeline
    width: int
    height: int
    elapsed_s: float

    @property
    def render_fps(self) -> float:
        """Frames rendered + encoded per second of wall time."""
        return self.timeline.n_frames / max(self.elapsed_s, 1e-9)


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def scale_scene(cfg: SceneConfig, factor: float, fps: float | None = None) -> SceneConfig:
    """Scale every pixel size of a scene (board, pins, shadows, hands, overlay); optionally set fps."""
    b, p, o = cfg.board, cfg.pins, cfg.output
    board = b.model_copy(
        update={
            "diameter_px": b.diameter_px * factor,
            "center": (b.center[0] * factor, b.center[1] * factor),
            "rim_width_px": b.rim_width_px * factor,
            "shadow_blur_px": b.shadow_blur_px * factor,
            "shadow_offset_px": (b.shadow_offset_px[0] * factor, b.shadow_offset_px[1] * factor),
        }
    )
    pins = p.model_copy(
        update={
            "radius_px": p.radius_px * factor,
            "inset_px": p.inset_px * factor,
            "label_size_px": p.label_size_px * factor,
        }
    )
    output = o.model_copy(
        update={"width": _even(o.width * factor), "height": _even(o.height * factor), "fps": fps or o.fps}
    )
    h = cfg.hands
    hands = h.model_copy(
        update={
            "shoulder_anchors": {k: (v[0] * factor, v[1] * factor) for k, v in h.shoulder_anchors.items()},
            "wrap_radius_px": h.wrap_radius_px * factor,
            "spool_anchor": (h.spool_anchor[0] * factor, h.spool_anchor[1] * factor),
            "support_min_dist_px": h.support_min_dist_px * factor,
            "shadow": h.shadow.model_copy(
                update={
                    "offset": (h.shadow.offset[0] * factor, h.shadow.offset[1] * factor),
                    "blur_px": h.shadow.blur_px * factor,
                }
            ),
        }
    )
    ov = cfg.overlay
    overlay = ov.model_copy(
        update={
            k: getattr(ov, k) * factor
            for k in (
                "margin_px",
                "counter_size_px",
                "title_size_px",
                "watermark_size_px",
                "bar_height_px",
            )
        }
    )
    return cfg.model_copy(
        update={"output": output, "board": board, "pins": pins, "hands": hands, "overlay": overlay}
    )


def preview_scene(cfg: SceneConfig) -> SceneConfig:
    """--preview: half resolution, 15 fps (docs/04 §9)."""
    return scale_scene(cfg, PREVIEW_SCALE, PREVIEW_FPS)


def unsupported_features(cfg: SceneConfig) -> list[str]:
    """Scene features enabled in the config but not rendered yet by the Level 1 pipeline."""
    notes = []
    return notes


def draw_hand_layers(
    frame: np.ndarray,
    canvas: ThreadCanvas,
    hands: HandAnimator,
    scene: SceneConfig,
    t: float,
    camera: CameraRig | None = None,
    view: TiltView | None = None,
    image: tuple[np.ndarray | None, np.ndarray | None] | None = None,
) -> None:
    """Layers 7, 9, 10 with the hand (docs/04 §5.6-5.7), drawn on the camera's output frame (in place):
    free thread to the spool, taut thread from the last hooked pin to the fingertip, the hand's soft
    shadow, then the (motion-blurred) hand. Threads and sprites go through the camera matrix, so they
    stay sharp while the camera zooms (the hand uses its high-detail sprites). `view` (tilted scenes):
    `canvas` / `hands` work on the plane canvas, everything goes through the table homography.
    `image` (cinematic mode, task 5.11): (premultiplied RGBA, 2x3 image -> layout px) drawn instead of
    the main hand's sprites; `(None, None)` hides the main hand for this frame."""
    import numpy as np

    from stringart.render.hand import FREE_OPACITY, free_thread_points, knot_ring
    from stringart.render.scene import pin_radius
    from stringart.render.view import apply_h

    samples = hands.samples(t, 1.0 / scene.output.fps)
    st, pl = samples[-1]
    cam, zoom = None, 1.0
    if camera is not None and camera.enabled:
        cv = camera.view(t)
        cam, zoom = camera.matrix(cv, camera.frame_center), float(cv.zoom)
    if view is not None:
        cam = view.H if cam is None else np.vstack([cam, [0.0, 0.0, 1.0]]) @ view.H

    def out(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return pts if cam is None else apply_h(cam, pts)

    for pin in hands.knot_pins(t):  # a few turns of thread left on the first / last pin
        ring = knot_ring(pin, pin_radius(scene, hands.rig.geometry), hands.motion.px_unit)
        canvas.draw_strand(frame, out(ring), min(3.0 * canvas.alpha * zoom, 1.0))
    holding = st.phase not in ("withdraw", "gone")  # the thread is cut before the hand leaves
    fade = hands.opacity  # fast_mode: fade also fades the threads held by the hand
    if scene.thread.free_end_to_spool and holding:
        slack = 1.0 - hands.rig.reach(pl.side, pl.thread_exit)
        free = free_thread_points(pl.thread_exit, scene.hands.spool_anchor, slack)
        canvas.draw_strand(frame, out(free), min(canvas.alpha * FREE_OPACITY * zoom * fade, 1.0))
    if holding and st.phase != "enter":
        taut = canvas.taut_path(st.line, st.xy, wrapping=st.phase == "wrap")
        canvas.draw_strand(frame, out(taut), min(canvas.line_alpha(st.line) * zoom * fade, 1.0))
    if image is not None:
        hands.render_image(frame, st, image[0], image[1], cam, zoom)
    else:
        hands.render_samples(frame, samples, cam, zoom)


@dataclass
class RenderSetup:
    """Everything `render_video` builds before the frame loop (shared with the cinematic hand track,
    task 5.11, which must replay exactly the same hand animation)."""

    seq: np.ndarray
    n_pins: int
    numbering: object
    resolution: int
    view: TiltView | None
    plane: SceneConfig
    layers: object
    canvas: ThreadCanvas
    timeline: Timeline
    camera: CameraRig
    hands: HandAnimator | None


def build_render(sequence_file: Path, scene: SceneConfig) -> RenderSetup:
    """Load the sequence and build layers, thread canvas, timeline, camera and hands for `scene`."""
    import numpy as np

    from stringart.generator.export import load_sequence_file
    from stringart.render.camera import CameraRig
    from stringart.render.canvas import ThreadCanvas
    from stringart.render.scene import build_static_layers, pin_radius
    from stringart.render.timeline import build_timeline
    from stringart.render.view import TiltView

    doc = load_sequence_file(Path(sequence_file))
    if doc.is_multicolor:
        raise ValueError(f"{sequence_file}: multicolor (schema v2) video rendering is task 5.16")
    seq = doc.indices()
    n_pins, numbering = doc.board.num_pins, doc.board.pin_numbering
    resolution = int(doc.algorithm.params.get("resolution", 600))
    thread_color = scene.thread.color or doc.thread.color

    view = TiltView.from_scene(scene)  # task 5.10: 3/4 tilted camera (None: top-down)
    plane = scene if view is None else view.plane_scene(scene)  # the flat layout the scene is drawn on
    layers = build_static_layers(plane, n_pins, numbering, resolution)
    th = scene.thread
    canvas = ThreadCanvas(
        layers,
        seq,
        n_pins,
        numbering,
        doc.thread.opacity,
        resolution,
        thread_color,
        pin_radius_px=pin_radius(scene, layers.geometry) if th.tangent_offset else 0.0,
        jitter=th.jitter,
        opacity_jitter=th.opacity_jitter,
        vibration=th.fresh_vibration,
        seed=th.seed,
    )
    timeline = build_timeline(canvas.num_lines, scene.timing, scene.output.fps)

    use_hands = scene.hands.enabled and canvas.num_lines > 0  # nothing to string: no hand
    focus = None
    cam_cfg = scene.camera
    if use_hands and cam_cfg.intro_zoom > 1 and cam_cfg.intro_focus_first_pin:
        # the intro close-up shows the hand tying the first knot
        pan = scene.camera.intro_pan_deg if scene.camera.intro_pan else 0.0
        focus = float(np.degrees(layers.geometry.angles[int(seq[0])])) - pan / 2.0
    camera = CameraRig(
        scene,
        layers.geometry,
        timeline.intro_s,
        timeline.draw_end_s,
        timeline.duration_s,
        seed=th.seed,
        focus_deg=focus,
        project=None if view is None else view.project,
    )
    hands = None
    if use_hands:
        from stringart.render.hand import HandAnimator

        hands = HandAnimator(
            plane.hands,
            layers.geometry,
            (plane.output.width, plane.output.height),
            seq,
            timeline.line_start,
            timeline.line_end,
            detail=scene.camera.intro_zoom if camera.enabled else 1.0,
            intro_start=0.0,
            outro_end=timeline.duration_s,
            line_pace=timeline.line_pace,
            line_rest=timeline.line_rest,
            view=view,
        )
    return RenderSetup(
        seq, n_pins, numbering, resolution, view, plane, layers, canvas, timeline, camera, hands
    )


def render_video(
    sequence_file: Path,
    scene: SceneConfig,
    output: Path,
    progress: Callable[[int, int], None] | None = None,
    hand_frames: Path | None = None,
) -> RenderOutput:
    """Render a Level 1 making-of video (threads appear on the board) to `output` (.mp4).

    Also writes `<output stem>.thumb.png` (last frame) and `<output stem>.markers.json`.
    `hand_frames`: directory of Blender-rendered hand frames (cinematic mode, task 5.11) drawn instead
    of the sprites on the frames they cover.
    """
    import numpy as np
    from PIL import Image

    from stringart.geometry.pins import indices_to_labels
    from stringart.render.compositor import Overlay, PostFx
    from stringart.render.encoder import VideoEncoder
    from stringart.render.scene import build_static_layers
    from stringart.render.timeline import write_markers

    t0 = time.perf_counter()
    rs = build_render(sequence_file, scene)
    seq, n_pins, numbering, resolution = rs.seq, rs.n_pins, rs.numbering, rs.resolution
    view, plane, layers, canvas = rs.view, rs.plane, rs.layers, rs.canvas
    timeline, camera, hands = rs.timeline, rs.camera, rs.hands
    th = scene.thread
    cine = None
    if hand_frames is not None:
        from stringart.render.cinematic import CinematicFrames

        if hands is None:
            raise ValueError("--hand-frames needs a scene with hands enabled")
        cine = CinematicFrames.load(Path(hand_frames), scene, timeline.n_frames)
    zoom = scene.camera.intro_zoom
    if camera.enabled and zoom > 1 and timeline.intro_s > 0:
        # sharp close-up: the static scene (no thread yet during the intro) rendered at zoom x
        hires = build_static_layers(scale_scene(plane, zoom), n_pins, numbering, resolution).compose()
        if view is not None:  # the sharp source in screen space
            import cv2

            from stringart.render.view import scaled_homography

            size = (int(round(scene.output.width * zoom)), int(round(scene.output.height * zoom)))
            m = scaled_homography(view.H, zoom, zoom)
            hires = cv2.warpPerspective(
                hires, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        camera.set_hires_source(hires, zoom)
    post = PostFx(scene.post, scene.output.width, scene.output.height, seed=th.seed)
    labels = indices_to_labels(seq, n_pins, numbering.first_index)
    overlay = Overlay(scene.overlay, scene.output.width, scene.output.height, np.asarray(labels))

    output = Path(output)
    stem = output.with_suffix("")
    w, h = scene.output.width, scene.output.height
    frame = np.empty_like(layers.below)
    shown_buf = np.empty((h, w, 4), np.uint8)
    shown = frame
    with VideoEncoder(output, w, h, fps=scene.output.fps, crf=scene.output.crf) as enc:
        for f in range(timeline.n_frames):
            t = timeline.frame_time(f)
            canvas.render_frame(
                frame,
                int(timeline.committed[f]),
                0.0 if hands is not None else float(timeline.progress[f]),
                t,
                timeline.line_end,
                timeline.line_durations,
            )
            pre = None if view is None else view.H
            if camera.enabled:
                shown = camera.apply(frame, t, shown_buf, pre)
            else:
                shown = frame if view is None else view.warp(frame, shown_buf)
            if hands is not None:  # after the camera: sharp hand and threads at any zoom
                image = None if cine is None else cine.image(f)
                draw_hand_layers(shown, canvas, hands, plane, t, camera, view, image)
            post.apply(shown, f)
            if overlay.enabled:  # screen space, after the post effects: crisp, not moved by the camera
                overlay.apply(shown, t, int(timeline.committed[f]))
            enc.write(shown)
            if progress is not None:
                progress(f + 1, timeline.n_frames)
    thumb = stem.with_name(stem.name + ".thumb.png")
    Image.fromarray(shown[..., :3]).save(thumb)
    markers = write_markers(timeline, stem.with_name(stem.name + ".markers.json"))
    return RenderOutput(output, thumb, markers, timeline, w, h, time.perf_counter() - t0)
