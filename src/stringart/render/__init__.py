"""Simulator: *.stringart.json -> making-of video (docs/04).

`render_video` runs the Level 1 pipeline (static scene, accumulated threads, timeline, ffmpeg); it is
shared by the CLI (task 2.5) and the UI (task 4.1). Multicolor files (schema v2, task 5.16) use a
`ColorThreadCanvas`, a thread-change pause between colour parts and one hand choreography per part
(`PartHands`: tie off the old thread, leave, come back and knot the new one, docs/04 §3.3).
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


class PartHands:
    """One `HandAnimator` per colour part (multicolor, task 5.16). Part p's choreography covers
    [start_p, end_p): its intro ties the new thread on, its outro ties off, cuts and leaves; the
    windows tile the video, so exactly one animator is active at any time."""

    def __init__(self, animators: list[HandAnimator], ends: list[float]) -> None:
        self.animators = animators
        self.ends = ends  # end of each part's window (video time)

    def active(self, t: float) -> int:
        """Index of the part whose hand works at video time t."""
        import bisect

        return min(bisect.bisect_right(self.ends, t), len(self.animators) - 1)

    @property
    def rig(self) -> object:
        """Rig of the first animator (sprites are shared)."""
        return self.animators[0].rig


def draw_hand_layers(
    frame: np.ndarray,
    canvas: ThreadCanvas,
    hands: HandAnimator | PartHands,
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

    knots: list[tuple[object, HandAnimator]] = []
    if isinstance(hands, PartHands):  # multicolor: knots of every part so far, then the active part
        p = hands.active(t)
        knots = [(canvas.part(q), hands.animators[q]) for q in range(p + 1)]  # type: ignore[attr-defined]
        canvas, hands = knots[-1][0], hands.animators[p]  # type: ignore[assignment]
    else:
        knots = [(canvas, hands)]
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

    for view_k, anim in knots:  # a few turns of thread left on the first / last pin
        for pin in anim.knot_pins(t):
            ring = knot_ring(pin, pin_radius(scene, anim.rig.geometry), anim.motion.px_unit)
            view_k.draw_strand(frame, out(ring), min(3.0 * canvas.alpha * zoom, 1.0))  # type: ignore[attr-defined]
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
    hands: HandAnimator | PartHands | None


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
    n_pins, numbering = doc.board.num_pins, doc.board.pin_numbering
    resolution = int(doc.algorithm.params.get("resolution", 600))

    view = TiltView.from_scene(scene)  # task 5.10: 3/4 tilted camera (None: top-down)
    plane = scene if view is None else view.plane_scene(scene)  # the flat layout the scene is drawn on
    layers = build_static_layers(plane, n_pins, numbering, resolution)
    th = scene.thread
    realism = {
        "pin_radius_px": pin_radius(scene, layers.geometry) if th.tangent_offset else 0.0,
        "jitter": th.jitter,
        "opacity_jitter": th.opacity_jitter,
        "vibration": th.fresh_vibration,
        "seed": th.seed,
    }
    changes: list[int] = []
    if doc.is_multicolor:  # colours come from the file (scene.thread.color does not apply)
        from stringart.render.canvas import ColorThreadCanvas

        threads = list(zip(doc.thread_indices(), doc.thread_colors(), strict=True))
        parts = [(o.thread, o.start, o.end) for o in doc.parts()]
        canvas = ColorThreadCanvas(
            layers, threads, parts, n_pins, numbering, doc.thread.opacity, resolution, **realism
        )
        changes = [int(x) for x in canvas.part_start[1:-1]]
    else:
        thread_color = scene.thread.color or doc.thread.color
        canvas = ThreadCanvas(
            layers, doc.indices(), n_pins, numbering, doc.thread.opacity, resolution, thread_color, **realism
        )
    seq = canvas.sequence
    timeline = build_timeline(canvas.num_lines, scene.timing, scene.output.fps, changes)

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
    hands: HandAnimator | PartHands | None = None
    if use_hands:
        from stringart.render.hand import HandAnimator

        detail = scene.camera.intro_zoom if camera.enabled else 1.0
        size = (plane.output.width, plane.output.height)
        if not doc.is_multicolor:
            hands = HandAnimator(
                plane.hands,
                layers.geometry,
                size,
                seq,
                timeline.line_start,
                timeline.line_end,
                detail=detail,
                intro_start=0.0,
                outro_end=timeline.duration_s,
                line_pace=timeline.line_pace,
                line_rest=timeline.line_rest,
                view=view,
            )
        else:
            hands = _part_hands(plane, layers, size, canvas, timeline, detail, view)  # type: ignore[arg-type]
    return RenderSetup(
        seq, n_pins, numbering, resolution, view, plane, layers, canvas, timeline, camera, hands
    )


CHANGE_OUT_SHARE = 0.45  # share of a thread change spent tying off and leaving (the rest: the new knot)


def _part_hands(
    plane: SceneConfig,
    layers: object,
    size: tuple[int, int],
    canvas: object,
    timeline: Timeline,
    detail: float,
    view: TiltView | None,
) -> PartHands:
    """One hand choreography per colour part: part p ties its thread on in the second share of the
    change pause before it and ties off / leaves in the first share of the pause after it."""
    from stringart.render.hand import CHANGE_CLEAN_S, CLEAN_HOLD_S, HandAnimator

    starts = canvas.part_start  # type: ignore[attr-defined]
    n_parts = len(starts) - 1
    animators: list[HandAnimator] = []
    ends: list[float] = []
    sprites = None
    for p in range(n_parts):
        g0, g1 = int(starts[p]), int(starts[p + 1])
        last = p == n_parts - 1
        if p == 0:
            t_in = 0.0
        else:
            gap = float(timeline.line_start[g0] - timeline.line_end[g0 - 1])
            t_in = float(timeline.line_end[g0 - 1]) + CHANGE_OUT_SHARE * gap
        if last:
            t_out = timeline.duration_s
        else:
            gap = float(timeline.line_start[g1] - timeline.line_end[g1 - 1])
            t_out = float(timeline.line_end[g1 - 1]) + CHANGE_OUT_SHARE * gap
        part = canvas.part(p)  # type: ignore[attr-defined]
        anim = HandAnimator(
            plane.hands,
            layers.geometry,  # type: ignore[attr-defined]
            size,
            part.sequence,
            timeline.line_start[g0:g1],
            timeline.line_end[g0:g1],
            sprites=sprites,
            detail=detail,
            intro_start=t_in,
            outro_end=t_out,
            line_pace=timeline.line_pace[g0:g1] if len(timeline.line_pace) else None,
            line_rest=timeline.line_rest[g0:g1] if len(timeline.line_rest) else None,
            view=view,
            clean_hold_s=CLEAN_HOLD_S if last else CHANGE_CLEAN_S,
        )
        sprites = anim.rig.sprites  # loaded once, shared by every part
        animators.append(anim)
        ends.append(t_out)
    return PartHands(animators, ends)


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

        if isinstance(hands, PartHands):
            raise ValueError("--hand-frames (cinematic) is not supported for multicolor files")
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
    pairs, line_colors = None, None
    if hasattr(canvas, "line_pins"):  # multicolor: (from, to) per line in stringing order + colours
        first = numbering.first_index
        pairs = np.asarray(indices_to_labels(canvas.line_pins.ravel(), n_pins, first)).reshape(-1, 2)
        line_colors = [canvas.colors[int(k)] for k in canvas.line_thread]
    overlay = Overlay(
        scene.overlay, scene.output.width, scene.output.height, np.asarray(labels), pairs, line_colors
    )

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
    if scene.audio.enabled:  # tick SFX + music muxed after the video stream (docs/04 §8.1)
        from stringart.render.audio import add_audio

        add_audio(output, timeline, scene.audio)
    thumb = stem.with_name(stem.name + ".thumb.png")
    Image.fromarray(shown[..., :3]).save(thumb)
    markers = write_markers(timeline, stem.with_name(stem.name + ".markers.json"))
    return RenderOutput(output, thumb, markers, timeline, w, h, time.perf_counter() - t0)
