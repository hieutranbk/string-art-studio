"""Cinematic hand frames (experimental, task 5.11): one Blender render per video frame. docs/04 §5.9.

Run with Blender (not the project venv), after `stringart cinematic-track ... -o <dir>`:

    blender -b --python scripts/hands/blender_cinematic.py -- <dir> [--samples 32] [--force]

Reads <dir>/track.json and, for every frame of the track, poses the MPFB right arm of
`blender_hand.py` (same model, forearm and finger poses as the sprites):
  - the finger pose is the track's pose, blended in 3D with the pose being faded out;
  - the elbow bend is solved so that the shoulder lies at the track's distance from the fingertip (the
    forearm and hand do not move with the bend, so one pose gives the elbow -> fingertip offset and the
    bend follows from a 1-D search);
  - an orthographic top-down camera is turned so that the fingertip -> shoulder direction matches the
    track's heading, scaled to `px_per_unit x zoom` render px per Blender unit (one render pixel per
    output pixel) and cropped to the part of the arm inside the visible frame;
  - the sun follows the scene light (the track's towards-light direction in image axes).
Writes <dir>/f<frame>.beauty.png (natural nails, the scene's bracelet / ring), .nails.png (white gloss
polish only) and .nailtip.png (French-tip mask + finger id), and <dir>/frames.json with the render
pixel of the fingertip, the actual zoom and the render time. Frames already in frames.json are skipped
unless --force. Left hands come mirrored in the track and are flipped back by the renderer.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_hand as bh  # noqa: E402

MARGIN = 0.004  # Blender units around the arm (anti-aliasing, soft edges)
MAX_SIDE = 6000  # render pixels; larger crops lower the resolution
NAIL_SAMPLES = 8  # the nail passes are masks: few samples


def _args() -> tuple[Path, int, bool]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("usage: blender -b --python blender_cinematic.py -- <dir> [--samples N] [--force]")
    samples, force = 32, "--force" in argv
    if "--samples" in argv:
        samples = int(argv[argv.index("--samples") + 1])
    return Path(argv[0]).resolve(), samples, force


def _thumb_weights(thumb) -> dict[str, float]:
    if isinstance(thumb, str):
        return {thumb: 1.0}
    a, b = thumb["between"]
    return {a: 1.0 - thumb["w"], b: thumb["w"]}


def blend_spec(prev: str | None, pose: str, u: float) -> dict:
    """Pose spec between `prev` (weight 1 - u) and `pose` (weight u), linear in the joint angles."""
    if prev is None or u >= 1.0 or prev == pose:
        return bh.POSES[pose]
    pa, pb = bh.POSES[prev], bh.POSES[pose]
    hand = tuple(x + (y - x) * u for x, y in zip(pa["hand"], pb["hand"], strict=True))
    fingers = {
        f: tuple(x + (y - x) * u for x, y in zip(pa["fingers"][f], pb["fingers"][f], strict=True))
        for f in pa["fingers"]
    }
    tw: dict[str, float] = {}
    for k, w in _thumb_weights(pa["thumb"]).items():
        tw[k] = tw.get(k, 0.0) + (1.0 - u) * w
    for k, w in _thumb_weights(pb["thumb"]).items():
        tw[k] = tw.get(k, 0.0) + u * w
    top = sorted(tw.items(), key=lambda kv: -kv[1])[:2]
    if len(top) == 1 or top[1][1] < 1e-6:
        thumb = top[0][0]
    else:
        thumb = {"between": (top[0][0], top[1][0]), "w": top[1][1] / (top[0][1] + top[1][1])}
    return {"hand": hand, "fingers": fingers, "thumb": thumb}


def pinch(model: bh.HandModel) -> Vector:
    return (model.world("finger1-3.R", True) + model.world("finger2-3.R", True)) / 2


def _shoulder_offset(bend: float, length: float) -> Vector:
    """Horizontal shoulder - elbow vector for an elbow bend (upper arm along upper_arm_dir)."""
    u = Vector(bh.upper_arm_dir(bend)).normalized()
    return Vector((-u.x * length, -u.y * length))


def solve_bend(elbow_from_tip: Vector, length: float, need: float) -> float:
    """Elbow bend (degrees) whose shoulder lies `need` units (horizontally) from the fingertip."""
    e = Vector((elbow_from_tip.x, elbow_from_tip.y))

    def dist(b: float) -> float:
        return (e + _shoulder_offset(b, length)).length

    grid = [0.5 * i for i in range(301)]  # 0 .. 150 degrees
    best = min(grid, key=lambda b: abs(dist(b) - need))
    lo, hi = max(best - 0.5, 0.0), min(best + 0.5, 150.0)
    for _ in range(30):  # golden-section refinement of |dist - need|
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if abs(dist(m1) - need) < abs(dist(m2) - need):
            hi = m2
        else:
            lo = m1
    return (lo + hi) / 2


def _mesh_points(obj: bpy.types.Object) -> list[Vector]:
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in mesh.vertices]
    ev.to_mesh_clear()
    return pts


def place_camera(
    cam, model, origin: Vector, roll: float, ppu: float, view_uv
) -> tuple[int, int, float, float, float] | None:
    """Top-down ortho camera rolled by `roll`, ppu render px per unit, cropped to the arm inside the
    view rectangle (camera-axis coordinates relative to `origin`). Returns (W, H, u0 px, v1 px, ppu)
    or None when nothing of the arm is visible."""
    cx = Vector((math.cos(roll), math.sin(roll), 0.0))
    cy = Vector((-math.sin(roll), math.cos(roll), 0.0))
    pts = _mesh_points(model.body)
    for objs in model.accessories.values():
        pts += [p for o in objs if not o.hide_render for p in _mesh_points(o)]
    us = [(p - origin).dot(cx) for p in pts]
    vs = [(p - origin).dot(cy) for p in pts]
    vu, vv = [x for x, _ in view_uv], [y for _, y in view_uv]
    u0, u1 = max(min(us) - MARGIN, min(vu)), min(max(us) + MARGIN, max(vu))
    v0, v1 = max(min(vs) - MARGIN, min(vv)), min(max(vs) + MARGIN, max(vv))
    if u1 <= u0 or v1 <= v0:
        return None
    ppu = min(ppu, MAX_SIDE / (u1 - u0), MAX_SIDE / (v1 - v0))
    w, h = max(1, math.ceil((u1 - u0) * ppu)), max(1, math.ceil((v1 - v0) * ppu))
    u1, v0 = u0 + w / ppu, v1 - h / ppu
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    cam.data.ortho_scale = max(w, h) / ppu
    mid = origin + cx * ((u0 + u1) / 2) + cy * ((v0 + v1) / 2)
    cam.location = (mid.x, mid.y, max(p.z for p in pts) + 1.0)
    cam.rotation_euler = (0.0, 0.0, roll)
    return w, h, u0 * ppu, v1 * ppu, ppu


def set_sun(roll: float, towards_img) -> None:
    """Sun from the scene light: towards-light vector in image axes (x right, y down, z up)."""
    cx = Vector((math.cos(roll), math.sin(roll), 0.0))
    cy = Vector((-math.sin(roll), math.cos(roll), 0.0))
    lx, ly, lz = towards_img
    towards = (cx * lx - cy * ly + Vector((0.0, 0.0, lz))).normalized()
    sun = bpy.data.objects["sun"]
    sun.rotation_euler = (-towards).to_track_quat("-Z", "Y").to_euler()


def main() -> None:
    out, samples, force = _args()
    track = json.loads((out / "track.json").read_text())
    if abs(track["sprite_px_per_unit"] - bh.PX_PER_UNIT) > 1e-6:
        raise SystemExit(f"track sprite scale {track['sprite_px_per_unit']} != PX_PER_UNIT {bh.PX_PER_UNIT}")
    done_path = out / "frames.json"
    done = json.loads(done_path.read_text()) if done_path.exists() and not force else {"frames": {}}
    style = track["style"]
    show = {style["bracelet"]} if style["bracelet"] != "none" else set()
    if style["ring"]:
        show.add("ring")

    model = bh.HandModel()
    cam = bh.setup_scene()
    scene = bpy.context.scene
    holdout = bh._holdout()
    white_polish = bh._principled("polish_white", (0.92, 0.92, 0.92), 0.15, coat=0.8)
    tip_mat = bh._emission_from_attribute("nail_tip", "nail_tip")
    mats = model.body.data.materials
    model.full_arm(True)
    model.pose(bh.POSES[bh.ARM_HAND_POSE])  # records the reference forearm roll (as the arm sprites)
    length = (model.world("lowerarm01.R") - model.world("upperarm01.R")).length
    t_all = time.perf_counter()
    n_new = 0
    for fr in track["frames"]:
        key = str(fr["frame"])
        if key in done["frames"]:
            continue
        t0 = time.perf_counter()
        k = fr["px_per_unit"]
        view_uv = [(x / k, -y / k) for x, y in fr["view_rel"]]
        entry: dict = {"empty": True}
        if fr["visible"]:
            spec = blend_spec(fr["prev_pose"], fr["pose"], fr["blend"])
            model.pose(spec)
            p = pinch(model)
            need = fr["reach_px"] / k
            bend = solve_bend(model.world("lowerarm01.R") - p, length, need)
            model.pose(spec, upper=bh.upper_arm_dir(bend))
            model.build_accessories()
            for name, objs in model.accessories.items():
                for o in objs:
                    o.hide_render = name not in show
            p, s = pinch(model), model.world("upperarm01.R")
            roll = math.radians(fr["heading_deg"]) + math.atan2(s.y - p.y, s.x - p.x)
            ppu = k * fr["zoom"]
            placed = place_camera(cam, model, p, roll, ppu, view_uv)
            if placed is not None:
                w, h, px, py, ppu = placed
                set_sun(roll, fr["light"])
                stem = out / f"f{fr['frame']:05d}"
                scene.eevee.taa_render_samples = samples
                mats[0], mats[model.nail_slot] = model.skin_mat, model.nail_natural
                bh.render(stem.with_suffix(".beauty.png"))
                hidden = [o for objs in model.accessories.values() for o in objs if not o.hide_render]
                for o in hidden:
                    o.hide_render = True
                scene.eevee.taa_render_samples = NAIL_SAMPLES
                mats[0], mats[model.nail_slot] = holdout, white_polish
                bh.render(stem.with_suffix(".nails.png"))
                mats[model.nail_slot] = tip_mat
                bh.render(stem.with_suffix(".nailtip.png"))
                mats[0], mats[model.nail_slot] = model.skin_mat, model.nail_natural
                for o in hidden:
                    o.hide_render = False
                reach = Vector((s.x - p.x, s.y - p.y)).length
                entry = {
                    "size": [w, h],
                    "pinch": [round(-px - 0.5, 3), round(py - 0.5, 3)],
                    "zoom": round(ppu / k, 6),
                    "bend_deg": round(bend, 3),
                    "reach_error_px": round((reach - need) * k, 3),
                }
        entry["seconds"] = round(time.perf_counter() - t0, 3)
        done["frames"][key] = entry
        n_new += 1
        done_path.write_text(json.dumps(done, indent=1))
        print("frame", key, entry.get("size", "empty"), entry["seconds"], "s")
    total = time.perf_counter() - t_all
    done["samples"] = samples
    done_path.write_text(json.dumps(done, indent=1))
    print(f"{n_new} frames in {total:.1f} s ({total / max(n_new, 1):.2f} s/frame)")


if __name__ == "__main__":
    main()
