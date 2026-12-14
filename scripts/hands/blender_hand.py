"""Render craftsman hand sprites with Blender + MPFB2 (CC0 MakeHuman assets). docs/04 §5.2.

Run with Blender (not the project venv):

    blender -b --python scripts/hands/blender_hand.py -- <raw_out_dir> [pose ...]

For every pose it writes raw top-down orthographic renders (transparent film) into <raw_out_dir>:
  <pose>.beauty.png   hand + forearm, natural nails
  <pose>.nails.png    only the nails, white gloss polish (rest held out) -> shading for recolouring
  <pose>.nailtip.png  only the nails, emission = French-tip mask
  <pose>.acc_<name>.png  one accessory (bracelet / ring), hand held out
  <pose>.passes.npz, <pose>.acc_<name>.passes.npz   render passes of the beauty / accessory renders
                      (float16, Position float32; linear): diffuse / glossy colour + light, emission,
                      environment, normal (world), ambient occlusion, position; for relighting (task 5.7)
  arm_<k>.beauty.png + arm_<k>.passes.npz   reach level k (task 5.9): the whole arm up to the shoulder
                      with the elbow bent by ARM_LEVELS[k] (the forearm is the one shared by all poses),
                      camera rolled so that the upper arm leaves the image through its bottom edge,
                      half resolution
and raw.json with the projected anchor points.

Poses named in SEQUENCES between two key poses are interpolated (finger frames of the wrap and tug
phases, task 5.9). `pack_hand_sprites.py` (project venv) turns these into the runtime sprite set in
assets/hands/.

Tilted views (task 5.10, 3/4 layouts): `-- <raw_out_dir> --tilt 35 [--azimuths 12] [pose | arm ...]`
renders every pose (beauty, nails, nail tips, accessories; no relighting passes) and reach level with
an orthographic camera tilted 35 degrees from the vertical, orbiting the vertical axis in `azimuths`
steps, the sun turning with it (the light stays fixed relative to the camera). Each azimuth goes to
<raw_out_dir>/a<deg>/ with its own raw.json, which also holds the world position of every anchor and
the camera's world -> pixel projection, so the packer can relate the tilted views to the top-down set.

Image convention: the upper arm enters from the bottom edge pointing straight up (+Y world = up in
the image), the right hand is palm down, light comes from the upper left like the rest of the scene.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh  # noqa: F401  (kept for interactive debugging)
import bpy
import numpy as np
import OpenImageIO as oiio
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.materialservice import MaterialService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

# ----------------------------------------------------------------------------- model

MACRO = {
    "gender": 0.0,  # female
    "age": 0.45,  # ~22 years
    "muscle": 0.3,
    "weight": 0.35,
    "proportions": 0.8,
    "height": 0.5,
    "cupsize": 0.5,
    "firmness": 0.5,
    "race": {"asian": 0.7, "caucasian": 0.3, "african": 0.0},
}
HAND_TARGETS = {  # slender young hand
    "hands/r-hand-fingers-length-incr": 0.5,
    "hands/r-hand-fingers-diameter-decr": 0.6,
    "hands/r-hand-scale-decr": 0.15,
    "hands/measure-wrist-circ-decr": 0.5,
}
SKIN_RGB = (0.78, 0.55, 0.43)  # linear base colour, light warm skin
SKIN_ROUGHNESS = 0.55
ARM_GROUPS_PREFIX = ("finger", "metacarpal")
ARM_BONES = ("upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R")
PX_PER_UNIT = 3600.0  # render scale: knuckle span ~0.07 -> ~250 px hand

# ----------------------------------------------------------------------------- poses
# the hand direction is a world vector (x right, y up in the image, z towards the camera);
# finger curls are local X rotations in degrees per joint (positive = towards the palm);
# thumb: "ik" target ("index_tip" | "index_mid" | None) or explicit curls.

POSES: dict[str, dict] = {
    "pinch": {  # thumb and index hold the thread, other fingers trail loosely; nails visible
        "hand": (-0.30, 1.0, -0.04),
        "fingers": {2: (16, 18, 8), 3: (20, 14, 6), 4: (24, 14, 6), 5: (28, 14, 6)},
        "thumb": "index_tip",
    },
    "pinch_reach": {  # straighter elbow, reaching a far pin
        "hand": (-0.12, 1.0, -0.10),
        "fingers": {2: (12, 16, 8), 3: (16, 12, 6), 4: (20, 12, 6), 5: (24, 12, 6)},
        "thumb": "index_tip",
    },
    "wrap_a": {  # wrist bent towards the thumb, index stretched guiding the thread around the pin
        "hand": (-0.62, 1.0, -0.20),
        "fingers": {2: (4, 8, 6), 3: (24, 18, 8), 4: (28, 18, 8), 5: (32, 18, 8)},
        "thumb": "index_mid",
    },
    "wrap_b": {  # wrist bent towards the little finger, index hooking the thread
        "hand": (-0.08, 1.0, -0.16),
        "fingers": {2: (30, 34, 14), 3: (22, 16, 6), 4: (26, 16, 6), 5: (30, 16, 6)},
        "thumb": "index_tip",
    },
    "tug": {  # wrist cocked back, pulling the thread tight
        "hand": (-0.15, 1.0, 0.08),
        "fingers": {2: (18, 20, 8), 3: (24, 16, 6), 4: (28, 16, 6), 5: (32, 16, 6)},
        "thumb": "index_tip",
    },
    "rest": {  # relaxed, resting on the rim
        "hand": (-0.28, 1.0, -0.14),
        "fingers": {2: (8, 10, 4), 3: (10, 10, 4), 4: (12, 12, 4), 5: (14, 12, 4)},
        "thumb": "index_side",
    },
}
# finger frames (task 5.9): (from pose, to pose, u, index hook); the wrap sequence hooks the index
# finger around the pin on its way from wrap_a to wrap_b, the tug cocks the wrist back from pinch
TWEENS: dict[str, tuple[str, str, float, float]] = {
    "wrap_1": ("wrap_a", "wrap_b", 0.2, 0.6),
    "wrap_2": ("wrap_a", "wrap_b", 0.4, 0.95),
    "wrap_3": ("wrap_a", "wrap_b", 0.6, 0.95),
    "wrap_4": ("wrap_a", "wrap_b", 0.8, 0.6),
    "tug_1": ("pinch", "tug", 1 / 3, 0.0),
    "tug_2": ("pinch", "tug", 2 / 3, 0.0),
}
HOOK_CURL = (6.0, 12.0, 8.0)  # extra index curl at full hook, degrees per joint
SEQUENCES = {
    "wrap": ("wrap_a", "wrap_1", "wrap_2", "wrap_3", "wrap_4", "wrap_b"),
    "tug": ("pinch", "tug_1", "tug_2", "tug"),
}
UPPER_ARM_DIR = (0.0, 1.0, -0.22)
# reach levels (task 5.9): elbow bend away from a straight arm, degrees; the elbow points outwards
# (clockwise of the forearm in the image), the upper arm keeps UPPER_ARM_DIR's slope towards the shoulder
ARM_LEVELS = {"arm_0": 105.0, "arm_1": 80.0, "arm_2": 58.0, "arm_3": 36.0, "arm_4": 14.0}
ARM_HAND_POSE = "rest"  # hand of the arm renders (hidden by the hand layer at runtime)
ARM_PX_PER_UNIT = 1800.0  # arms are smooth: half the hand resolution
ARM_CUT = 0.25  # the arm sprite ends this fraction of the upper arm before the shoulder joint
# tilted views (task 5.10): camera tilt from the vertical, azimuth steps, resolution, EEVEE samples
TILT_DEG = 35.0
TILT_AZIMUTHS = 12
TILT_PX_PER_UNIT = 2400.0
TILT_ARM_PX_PER_UNIT = 1200.0
TILT_SAMPLES = 32
LIGHT_DIR = (0.45, -0.55, -1.0)  # world direction the sun light travels (from the upper left)
# one shared forearm for every pose: the arm part of all sprites coincides, only the hand differs, so
# the renderer can anchor sprites on the arm and cross-fade poses without a double arm (task 3.3)
FOREARM_DIR = (-0.30, 1.0, -0.12)
SPREAD = {2: 4.0, 3: 0.0, 4: -5.0, 5: -10.0}  # local Z on the proximal phalanx, degrees

# ----------------------------------------------------------------------------- accessories

ACCESSORIES = ("silver_chain", "gold_bangle", "pearl_beads", "red_string", "ring")


def _tween(a: str, b: str, u: float, hook: float) -> dict:
    """Pose spec between key poses a and b (linear), the index finger hooked by `hook` x sin."""
    pa, pb = POSES[a], POSES[b]
    hand = tuple(x + (y - x) * u for x, y in zip(pa["hand"], pb["hand"], strict=True))
    fingers = {
        f: tuple(x + (y - x) * u for x, y in zip(pa["fingers"][f], pb["fingers"][f], strict=True))
        for f in pa["fingers"]
    }
    fingers[2] = tuple(c + hook * h for c, h in zip(fingers[2], HOOK_CURL, strict=True))
    thumb = pa["thumb"] if pa["thumb"] == pb["thumb"] else {"between": (pa["thumb"], pb["thumb"]), "w": u}
    return {"hand": hand, "fingers": fingers, "thumb": thumb}


POSES.update({name: _tween(*spec) for name, spec in TWEENS.items()})


def upper_arm_dir(bend_deg: float) -> tuple[float, float, float]:
    """Shoulder -> elbow direction for an elbow bent by `bend_deg` (0 = straight along the forearm)."""
    phi = math.atan2(FOREARM_DIR[1], FOREARM_DIR[0]) - math.radians(bend_deg)
    return (math.cos(phi), math.sin(phi), UPPER_ARM_DIR[2] / math.hypot(*UPPER_ARM_DIR[:2]))


def _args() -> tuple[Path, list[str], float | None, int]:
    """(raw_out_dir, names, tilt degrees or None, azimuth count)."""
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        raise SystemExit(
            "usage: blender -b --python blender_hand.py -- <raw_out_dir> [--tilt DEG] [--azimuths N]"
            " [pose | arm ...]"
        )
    tilt, n_az, rest = None, TILT_AZIMUTHS, []
    it = iter(argv[1:])
    for a in it:
        if a == "--tilt":
            tilt = float(next(it))
        elif a == "--azimuths":
            n_az = int(next(it))
        else:
            rest.append(a)
    return Path(argv[0]).resolve(), (rest or [*POSES, *ARM_LEVELS]), tilt, n_az


def _principled(
    name: str, rgb, roughness: float, metallic: float = 0.0, coat: float = 0.0
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if coat > 0:
        bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def _holdout() -> bpy.types.Material:
    mat = bpy.data.materials.new("holdout")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hold = nt.nodes.new("ShaderNodeHoldout")
    nt.links.new(hold.outputs[0], out.inputs["Surface"])
    return mat


def _emission_from_attribute(name: str, attr: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = attr
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


class HandModel:
    """MPFB young female, right arm only, rigged; nail material slot; accessories."""

    def __init__(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.body = HumanService.create_human(macro_detail_dict=MACRO)
        for target, weight in HAND_TARGETS.items():
            path = TargetService.target_full_path(target.split("/")[-1])
            if path:
                TargetService.load_target(self.body, path, weight=weight)
        self.rig = HumanService.add_builtin_rig(self.body, "default")
        MaterialService.create_v2_skin_material("skin", self.body)
        self._tint_skin()
        self._keep_right_arm()
        self._nail_slot()
        self._nail_tip_attribute()
        self.vl = bpy.context.view_layer
        self.pb = self.rig.pose.bones
        self.accessories: dict[str, list[bpy.types.Object]] = {}

    # -- setup

    def _tint_skin(self) -> None:
        mat = self.body.material_slots[0].material
        nodes = mat.node_tree.nodes
        nodes["colorgroup"].inputs["SkinColor"].default_value = (*SKIN_RGB, 1.0)
        nodes["bodygroup"].inputs["Roughness"].default_value = SKIN_ROUGHNESS

    def _keep_right_arm(self) -> None:
        names = {g.index: g.name for g in self.body.vertex_groups}
        for group, bones in (("keep_arm", ARM_BONES), ("keep_arm_full", (*ARM_BONES, "upperarm01.R"))):
            keep = self.body.vertex_groups.new(name=group)
            for v in self.body.data.vertices:
                w = sum(
                    g.weight
                    for g in v.groups
                    if g.group in names
                    and names[g.group].endswith(".R")
                    and (names[g.group] in bones or names[g.group].startswith(ARM_GROUPS_PREFIX))
                )
                if w > 0.5:
                    keep.add([v.index], 1.0, "REPLACE")
        m = self.body.modifiers.new("keep_arm", "MASK")
        m.vertex_group = "keep_arm"

    def full_arm(self, on: bool) -> None:
        """Keep the whole upper arm (arm renders) or only its lower half (hand poses)."""
        self.body.modifiers["keep_arm"].vertex_group = "keep_arm_full" if on else "keep_arm"
        self._update()

    def _nail_slot(self) -> None:
        g = self.body.vertex_groups["fingernails"].index
        nail_verts = {
            v.index for v in self.body.data.vertices if any(x.group == g and x.weight > 0.5 for x in v.groups)
        }
        self.nail_verts = nail_verts
        self.skin_mat = self.body.material_slots[0].material
        self.nail_natural = _principled("nail_natural", (0.85, 0.62, 0.58), 0.25, coat=0.3)
        self.body.data.materials.append(self.nail_natural)
        idx = len(self.body.data.materials) - 1
        for poly in self.body.data.polygons:
            if all(v in nail_verts for v in poly.vertices):
                poly.material_index = idx
        self.nail_slot = idx

    def _nail_tip_attribute(self) -> None:
        """Colour attribute 'nail_tip': R = 1 on the free edge (distal ~35%) of each nail, G = finger id.

        G is (finger index + 1) * 0.2 in linear light (thumb 0.2 ... little finger 1.0), so the packer
        can tell the five nails apart (per-finger colours)."""
        mesh = self.body.data
        attr = mesh.color_attributes.new("nail_tip", "FLOAT_COLOR", "POINT")
        bones = [self.rig.data.bones[f"finger{i}-3.R"] for i in range(1, 6)]
        mw = self.rig.matrix_world
        segs = [(mw @ b.head_local, mw @ b.tail_local) for b in bones]
        # rest-pose positions with the shape keys (body targets) applied: evaluate without modifiers,
        # so vertex indices match the base mesh
        states = [(m, m.show_viewport) for m in self.body.modifiers]
        for m, _ in states:
            m.show_viewport = False
        bpy.context.view_layer.update()
        ev = self.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        shaped = ev.to_mesh()
        cos = {vi: self.body.matrix_world @ shaped.vertices[vi].co for vi in self.nail_verts}
        ev.to_mesh_clear()
        for m, s in states:
            m.show_viewport = s
        bpy.context.view_layer.update()
        per_finger: dict[int, list[tuple[int, float]]] = {}
        for vi in self.nail_verts:
            p = cos[vi]
            best, bt, bd = 0, 0.0, 1e9
            for k, (h, t) in enumerate(segs):
                d = t - h
                tt = max(0.0, min(1.5, (p - h).dot(d) / d.length_squared))
                dist = (h + d * tt - p).length
                if dist < bd:
                    best, bt, bd = k, tt, dist
            per_finger.setdefault(best, []).append((vi, bt))
        for v in attr.data:
            v.color = (0, 0, 0, 1)
        for finger, items in per_finger.items():
            ts = [t for _, t in items]
            lo, hi = min(ts), max(ts)
            for vi, t in items:
                u = (t - lo) / max(hi - lo, 1e-6)
                val = min(max((u - 0.62) / 0.08, 0.0), 1.0)
                attr.data[vi].color = (val, (finger + 1) * 0.2, 0.0, 1)

    # -- posing

    def _update(self) -> None:
        self.vl.update()

    def world(self, bone: str, tail: bool = False) -> Vector:
        b = self.pb[bone]
        return self.rig.matrix_world @ (b.tail if tail else b.head)

    def aim(self, name: str, d, twist_deg: float = 0.0) -> None:
        d = Vector(d).normalized()
        b = self.pb[name]
        self._update()
        m = b.matrix.copy()
        y = m.col[1].xyz.normalized()
        q = Quaternion(d, math.radians(twist_deg)) @ y.rotation_difference(d)
        b.matrix = Matrix.LocRotScale(m.translation, q @ m.to_quaternion(), m.to_scale())
        self._update()

    def _x_axis(self, bone: str) -> Vector:
        return (self.rig.matrix_world.to_3x3() @ self.pb[bone].matrix.col[0].xyz).normalized()

    def _match_roll(self, bone: str, target_x: Vector) -> None:
        """Twist `bone` about its own axis so that its x axis points along `target_x` (projected)."""
        for _ in range(3):
            axis = (self.world(bone, True) - self.world(bone)).normalized()
            cur = self._x_axis(bone)
            cp = (cur - axis * cur.dot(axis)).normalized()
            tp = (target_x - axis * target_x.dot(axis)).normalized()
            ang = math.degrees(math.atan2(axis.dot(cp.cross(tp)), cp.dot(tp)))
            if abs(ang) < 0.05:
                break
            self.aim(bone, axis, ang)

    def _palm_down(self) -> None:
        """Twist the forearm so that the back of the hand faces the camera (+Z)."""
        for _ in range(3):
            f = (self.world("metacarpal2.R", True) - self.world("wrist.R")).normalized()
            s = (self.world("metacarpal1.R", True) - self.world("metacarpal4.R", True)).normalized()
            back = f.cross(s).normalized()
            axis = (self.world("lowerarm02.R", True) - self.world("lowerarm02.R")).normalized()
            up = Vector((0, 0, 1))
            bp = (back - axis * back.dot(axis)).normalized()
            upp = (up - axis * up.dot(axis)).normalized()
            ang = math.degrees(math.atan2(axis.dot(bp.cross(upp)), bp.dot(upp)))
            if abs(ang) < 0.05:
                break
            self.aim("lowerarm02.R", axis, ang)

    def reset_pose(self) -> None:
        for b in self.pb:
            b.matrix_basis = Matrix.Identity(4)
            for c in list(b.constraints):
                b.constraints.remove(c)
        self._update()

    def pose(self, spec: dict, upper=UPPER_ARM_DIR) -> None:
        self.reset_pose()
        self.aim("upperarm01.R", upper)
        self.aim("upperarm02.R", upper)
        self.aim("lowerarm01.R", FOREARM_DIR)
        # the forearm roll depends on the upper arm's orientation: pin it to the reference arm's, so
        # every reach level has the same forearm as the hand poses (task 5.9)
        if upper == UPPER_ARM_DIR:
            self.forearm_x = self._x_axis("lowerarm01.R")
        elif getattr(self, "forearm_x", None) is not None:
            self._match_roll("lowerarm01.R", self.forearm_x)
        self.aim("lowerarm02.R", FOREARM_DIR)
        self._palm_down()
        hand = Vector(spec["hand"]).normalized()
        f = (self.world("metacarpal2.R", True) - self.world("wrist.R")).normalized()
        self.aim("wrist.R", (self.world("wrist.R", True) - self.world("wrist.R")).normalized() + (hand - f))
        spread = spec.get("spread", SPREAD)
        for finger, curls in spec["fingers"].items():
            for j, c in enumerate(curls, start=1):
                b = self.pb[f"finger{finger}-{j}.R"]
                b.rotation_mode = "XYZ"
                b.rotation_euler = (
                    math.radians(c),
                    0.0,
                    math.radians(spread.get(finger, 0.0)) if j == 1 else 0.0,
                )
        self._update()
        thumb = spec["thumb"]
        if isinstance(thumb, (str, dict)):
            back = Vector((0, 0, 1))
            if isinstance(thumb, dict):  # tween: between two targets
                a, b = (self._thumb_target(k) for k in thumb["between"])
                target = a.lerp(b, thumb["w"])
            else:
                target = self._thumb_target(thumb)
            empty = bpy.data.objects.get("thumb_target") or bpy.data.objects.new("thumb_target", None)
            if empty.name not in bpy.context.scene.collection.objects:
                bpy.context.scene.collection.objects.link(empty)
            empty.location = target - back * 0.006
            ik = self.pb["finger1-3.R"].constraints.new("IK")
            ik.target = empty
            ik.chain_count = 3
            ik.iterations = 2000
        else:
            for j, c in enumerate(thumb, start=1):
                b = self.pb[f"finger1-{j}.R"]
                b.rotation_mode = "XYZ"
                b.rotation_euler = (math.radians(c), 0.0, 0.0)
        self._update()

    def _thumb_target(self, kind: str) -> Vector:
        if kind == "index_tip":
            return self.world("finger2-3.R", True)
        if kind == "index_mid":
            return self.world("finger2-2.R")
        # relaxed thumb resting beside the index finger
        side = (self.world("metacarpal1.R", True) - self.world("metacarpal4.R", True)).normalized()
        return self.world("finger2-1.R", True) + side * 0.016 - Vector((0, 0, 1)) * 0.004

    # -- accessories (rebuilt per pose, in posed world space)

    def _clear_accessories(self) -> None:
        for objs in self.accessories.values():
            for o in objs:
                bpy.data.objects.remove(o, do_unlink=True)
        self.accessories = {}

    def _wrist_ring(self, along: float) -> tuple[Vector, Vector, float]:
        """Center, axis and skin radius of the forearm cross-section `along` units before the wrist."""
        a = self.world("lowerarm02.R")
        w = self.world("lowerarm02.R", True)
        axis = (w - a).normalized()
        c = w - axis * along
        deps = bpy.context.evaluated_depsgraph_get()
        ev = self.body.evaluated_get(deps)
        mesh = ev.to_mesh()
        rs = []
        for v in mesh.vertices:
            p = ev.matrix_world @ v.co
            if abs((p - c).dot(axis)) < 0.006:
                rs.append((p - c - axis * (p - c).dot(axis)).length)
        ev.to_mesh_clear()
        r = sorted(rs)[len(rs) // 2] if rs else 0.025
        return c, axis, r

    def _orient(self, obj: bpy.types.Object, center: Vector, axis: Vector) -> None:
        obj.location = center
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(axis)

    def _torus(
        self, name: str, major: float, minor: float, mat, center, axis, seg=(64, 16)
    ) -> bpy.types.Object:
        bpy.ops.mesh.primitive_torus_add(
            major_radius=major, minor_radius=minor, major_segments=seg[0], minor_segments=seg[1]
        )
        o = bpy.context.active_object
        o.name = name
        o.data.materials.append(mat)
        bpy.ops.object.shade_smooth()
        self._orient(o, center, axis)
        return o

    def build_accessories(self) -> None:
        self._clear_accessories()
        silver = _principled("silver", (0.9, 0.9, 0.92), 0.18, metallic=1.0)
        gold = _principled("gold", (1.0, 0.78, 0.42), 0.3, metallic=0.85)
        pearl = _principled("pearl", (0.95, 0.92, 0.88), 0.25, coat=0.6)
        red = _principled("red_string", (0.55, 0.03, 0.03), 0.7)
        c, axis, r = self._wrist_ring(0.014)
        sag = Vector((0, 0, -1)) * 0.004
        # silver chain: alternating small links
        links = []
        n = 72
        rr = r + 0.003
        side = axis.orthogonal().normalized()
        for i in range(n):
            ang = 2 * math.pi * i / n
            rot = Quaternion(axis, ang)
            p = c + sag + rot @ side * rr
            bpy.ops.mesh.primitive_torus_add(
                major_radius=0.0021, minor_radius=0.00055, major_segments=16, minor_segments=6
            )
            o = bpy.context.active_object
            o.data.materials.append(silver)
            bpy.ops.object.shade_smooth()
            tangent = axis.cross(rot @ side).normalized()
            q = Vector((1, 0, 0)).rotation_difference(tangent)
            if i % 2:
                q = Quaternion(tangent, math.pi / 2) @ q
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = q
            o.location = p
            links.append(o)
        self.accessories["silver_chain"] = links
        cb, _, rb = self._wrist_ring(0.026)
        self.accessories["gold_bangle"] = [
            self._torus("gold_bangle", rb + 0.008, 0.0028, gold, cb + Vector((0, 0, -0.006)), axis)
        ]
        beads = []
        n = 22
        rr = r + 0.005
        for i in range(n):
            rot = Quaternion(axis, 2 * math.pi * i / n)
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0036, segments=16, ring_count=8)
            o = bpy.context.active_object
            o.data.materials.append(pearl)
            bpy.ops.object.shade_smooth()
            o.location = c + axis * 0.004 + sag + rot @ side * rr
            beads.append(o)
        self.accessories["pearl_beads"] = beads
        cs, _, rs_ = self._wrist_ring(0.006)
        knot_dir = Vector((0, 0, 1)) - axis * axis.z
        knot = []
        knot.append(self._torus("red_string", rs_ + 0.0015, 0.0011, red, cs, axis, seg=(64, 8)))
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0025, segments=12, ring_count=6)
        o = bpy.context.active_object
        o.data.materials.append(red)
        bpy.ops.object.shade_smooth()
        o.location = cs + knot_dir.normalized() * (rs_ + 0.0025)
        knot.append(o)
        self.accessories["red_string"] = knot
        # ring on the ring finger (proximal phalanx), small stone on top
        h = self.world("finger4-1.R")
        t = self.world("finger4-1.R", True)
        fa = (t - h).normalized()
        rc = h + (t - h) * 0.45
        # cross-section of this finger only: vertices skinned to finger4-1.R, posed, masks disabled
        # so that vertex indices match the base mesh
        masks = [(m, m.show_viewport) for m in self.body.modifiers if m.type == "MASK"]
        for m, _ in masks:
            m.show_viewport = False
        self._update()
        g = self.body.vertex_groups["finger4-1.R"].index
        own = {
            v.index for v in self.body.data.vertices if any(x.group == g and x.weight > 0.6 for x in v.groups)
        }
        ev = self.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = ev.to_mesh()
        pts = [ev.matrix_world @ mesh.vertices[i].co for i in own]
        ev.to_mesh_clear()
        for m, s in masks:
            m.show_viewport = s
        self._update()
        slab = [q for q in pts if abs((q - rc).dot(fa)) < 0.0025] or pts
        centroid = sum(slab, Vector()) / len(slab)
        rc = centroid - fa * (centroid - rc).dot(fa)
        rad = sorted((q - rc - fa * (q - rc).dot(fa)).length for q in slab)
        fr = rad[int(0.9 * (len(rad) - 1))] if rad else 0.008
        ring = [self._torus("ring", fr + 0.0009, 0.0008, gold, rc, fa, seg=(48, 8))]
        bpy.ops.mesh.primitive_ico_sphere_add(radius=0.0018, subdivisions=2)
        o = bpy.context.active_object
        o.data.materials.append(_principled("stone", (0.85, 0.9, 1.0), 0.05, coat=1.0))
        up = Vector((0, 0, 1)) - fa * fa.z
        o.location = rc + up.normalized() * (fr + 0.0025)
        ring.append(o)
        self.accessories["ring"] = ring


# ----------------------------------------------------------------------------- scene and render


def setup_scene() -> bpy.types.Object:
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.2
    sun.data.angle = math.radians(12)
    scene.collection.objects.link(sun)
    light_dir = Vector(LIGHT_DIR).normalized()  # from the upper left, like the board shadow
    sun.rotation_euler = light_dir.to_track_quat("-Z", "Y").to_euler()
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    # soft studio environment: bright warm top, darker floor -> metals have something to reflect
    nt = world.node_tree
    bg = nt.nodes["Background"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.18, 0.15, 0.12, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (1.0, 0.95, 0.88, 1)
    mapr = nt.nodes.new("ShaderNodeMapRange")
    mapr.inputs["From Min"].default_value = -1.0
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(tc.outputs["Normal"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mapr.inputs["Value"])
    nt.links.new(mapr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.55
    scene.world = world
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 64
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    return cam


def frame_camera(
    cam: bpy.types.Object,
    model: HandModel,
    margin: float = 0.03,
    roll: float = 0.0,
    px_per_unit: float = PX_PER_UNIT,
) -> None:
    """Top-down orthographic camera around the posed body, rolled by `roll` radians about z."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = model.body.evaluated_get(deps)
    mesh = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in mesh.vertices]
    ev.to_mesh_clear()
    cx = Vector((math.cos(roll), math.sin(roll), 0.0))
    cy = Vector((-math.sin(roll), math.cos(roll), 0.0))
    xs = [p.dot(cx) for p in pts]
    ys = [p.dot(cy) for p in pts]
    zs = [p.z for p in pts]
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    w, h = x1 - x0, y1 - y0
    scene = bpy.context.scene
    scene.render.resolution_x = int(round(w * px_per_unit))
    scene.render.resolution_y = int(round(h * px_per_unit))
    scene.render.resolution_percentage = 100
    cam.data.ortho_scale = max(w, h)
    mid = cx * ((x0 + x1) / 2) + cy * ((y0 + y1) / 2)
    cam.location = (mid.x, mid.y, max(zs) + 1.0)
    cam.rotation_euler = (0, 0, roll)


def tilt_axes(tilt_deg: float, az_deg: float) -> tuple[Vector, Vector, Vector]:
    """(image right, image up, view direction) of a camera tilted `tilt_deg` from the vertical,
    looking along the horizontal direction +Y turned by `az_deg` about z (0 = the top-down image up)."""
    t, a = math.radians(tilt_deg), math.radians(az_deg)
    r = Vector((math.cos(a), math.sin(a), 0.0))
    hor = Vector((-math.sin(a), math.cos(a), 0.0))
    f = hor * math.sin(t) + Vector((0.0, 0.0, -1.0)) * math.cos(t)
    return r, r.cross(f), f


def tilt_camera(
    cam: bpy.types.Object, model: HandModel, tilt_deg: float, az_deg: float, px_per_unit: float, margin=0.03
) -> None:
    """Orthographic camera tilted `tilt_deg`, azimuth `az_deg`, framing the posed body."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = model.body.evaluated_get(deps)
    mesh = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in mesh.vertices]
    ev.to_mesh_clear()
    r, u, f = tilt_axes(tilt_deg, az_deg)
    xs, ys, ds = [p.dot(r) for p in pts], [p.dot(u) for p in pts], [p.dot(f) for p in pts]
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    w, h = x1 - x0, y1 - y0
    scene = bpy.context.scene
    scene.render.resolution_x = int(round(w * px_per_unit))
    scene.render.resolution_y = int(round(h * px_per_unit))
    scene.render.resolution_percentage = 100
    cam.data.ortho_scale = max(w, h)
    cam.data.clip_end = max(ds) - min(ds) + 10.0
    cam.location = r * ((x0 + x1) / 2) + u * ((y0 + y1) / 2) + f * (min(ds) - 1.0)
    cam.rotation_euler = Matrix((r, u, -f)).transposed().to_euler()


def set_light(az_deg: float) -> None:
    """Sun along LIGHT_DIR turned by `az_deg` about z (fixed relative to a camera at that azimuth)."""
    sun = bpy.data.objects["sun"]
    d = Matrix.Rotation(math.radians(az_deg), 3, "Z") @ Vector(LIGHT_DIR).normalized()
    sun.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def projection(cam: bpy.types.Object) -> list[list[float]]:
    """2x4 affine world -> pixel of the (orthographic) camera, from projected basis points."""
    o = project(cam, Vector((0.0, 0.0, 0.0)))
    cols = [project(cam, Vector(e)) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    return [[c[i] - o[i] for c in cols] + [o[i]] for i in range(2)]


def project(cam: bpy.types.Object, p: Vector) -> list[float]:
    scene = bpy.context.scene
    v = world_to_camera_view(scene, cam, p)
    return [v.x * scene.render.resolution_x, (1 - v.y) * scene.render.resolution_y]


def render(path: Path) -> None:
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


# view layer passes kept for relighting (docs/09 §B.2); EEVEE fills them in the same render
PASSES = (
    "diffuse_color",
    "diffuse_direct",
    "diffuse_indirect",
    "glossy_color",
    "glossy_direct",
    "glossy_indirect",
    "emit",
    "environment",
    "normal",
    "ambient_occlusion",
    "position",
)


def enable_passes() -> None:
    vl = bpy.context.scene.view_layers[0]
    for name in PASSES:
        setattr(vl, f"use_pass_{name}", True)


def _read_exr(path: Path) -> dict[str, np.ndarray]:
    """Multilayer EXR -> {pass name: (h, w, k) float16}, scanline 0 at the top."""
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(f"cannot open {path}: {oiio.geterror()}")
    chans: dict[str, np.ndarray] = {}
    sub = 0
    while inp.seek_subimage(sub, 0):
        spec = inp.spec()
        data = np.asarray(inp.read_image(sub, 0, 0, spec.nchannels, "float"))
        data = data.reshape(spec.height, spec.width, spec.nchannels)
        for i, name in enumerate(spec.channelnames):
            chans[name] = data[..., i]
        sub += 1
    inp.close()
    groups: dict[str, list[str]] = {}
    for name in chans:
        layer, _, comp = name.rpartition(".")
        groups.setdefault(layer.split(".")[-1], []).append(name)
    order = "RGBAXYZ"
    out = {}
    for key, names in groups.items():
        names.sort(key=lambda n: order.find(n.rpartition(".")[2]))
        stack = np.dstack([chans[n] for n in names])
        out[key] = stack if key == "Position" else stack.astype(np.float16)  # z needs float32
    return out


def render_with_passes(png: Path, npz: Path) -> None:
    """One render: the PNG as before plus the relighting passes as a compressed npz."""
    scene = bpy.context.scene
    st = scene.render.image_settings
    exr = npz.with_suffix(".exr")
    st.media_type = "MULTI_LAYER_IMAGE"  # Blender 5: multilayer EXR
    st.file_format = "OPEN_EXR_MULTILAYER"
    st.color_depth = "32"
    st.exr_codec = "ZIP"
    render(exr)
    st.media_type = "IMAGE"
    st.file_format = "PNG"
    st.color_mode = "RGBA"
    st.color_depth = "8"
    bpy.data.images["Render Result"].save_render(str(png))
    np.savez_compressed(npz, **_read_exr(exr))
    exr.unlink()


def render_arm(model: HandModel, cam: bpy.types.Object, name: str, out: Path, meta: dict) -> None:
    """Reach level `name`: beauty + passes of the whole arm, upper arm leaving through the bottom."""
    up = upper_arm_dir(ARM_LEVELS[name])
    if getattr(model, "forearm_x", None) is None:
        model.pose(POSES[ARM_HAND_POSE])  # records the reference forearm roll
    model.full_arm(True)
    model.pose(POSES[ARM_HAND_POSE], upper=up)
    for objs in model.accessories.values():
        for o in objs:
            o.hide_render = True
    roll = math.atan2(up[1], up[0]) - math.pi / 2  # camera up = shoulder -> elbow
    frame_camera(cam, model, roll=roll, px_per_unit=ARM_PX_PER_UNIT)
    render_with_passes(out / f"{name}.beauty.png", out / f"{name}.passes.npz")
    model.full_arm(False)
    w = model.world
    shoulder, elbow = w("upperarm01.R"), w("lowerarm01.R")
    meta["arms"][name] = {
        "size": [bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y],
        "bend_deg": ARM_LEVELS[name],
        "px_per_unit": ARM_PX_PER_UNIT,
        "cam_x": [math.cos(roll), math.sin(roll), 0.0],
        "cam_y": [-math.sin(roll), math.cos(roll), 0.0],
        "wrist": project(cam, w("wrist.R")),
        "elbow": project(cam, elbow),
        "shoulder": project(cam, shoulder),
        "arm_cut": project(cam, shoulder + (elbow - shoulder) * ARM_CUT),
        "light_dir": list(LIGHT_DIR),
    }


def _pose_anchors(model: HandModel) -> dict[str, Vector]:
    w = model.world
    return {
        "fingertip": (w("finger1-3.R", True) + w("finger2-3.R", True)) / 2,
        "thread_exit": (w("finger1-1.R") + w("finger2-1.R")) / 2,
        "wrist": w("wrist.R"),
        "elbow": w("lowerarm01.R"),
        "index_knuckle": w("finger2-1.R"),
        "pinky_knuckle": w("finger5-1.R"),
    }


def render_tilted(model: HandModel, cam: bpy.types.Object, out: Path, names: list[str], tilt: float, n_az):
    """Task 5.10: every pose / reach level in `names` seen from `n_az` azimuths at `tilt` degrees."""
    scene = bpy.context.scene
    scene.eevee.taa_render_samples = TILT_SAMPLES
    holdout = _holdout()
    white_polish = _principled("polish_white", (0.92, 0.92, 0.92), 0.15, coat=0.8)
    tip_mat = _emission_from_attribute("nail_tip", "nail_tip")
    mats = model.body.data.materials
    azimuths = [round(360.0 * k / n_az, 3) for k in range(n_az)]
    metas = {}
    for az in azimuths:
        d = out / f"a{int(round(az)):03d}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / "raw.json"
        metas[az] = json.loads(path.read_text()) if path.exists() else {}
        metas[az].update(
            {"px_per_unit": TILT_PX_PER_UNIT, "tilt_deg": tilt, "azimuth_deg": az, "light_dir": None}
        )
        metas[az].setdefault("poses", {})
        metas[az].setdefault("arms", {})
        metas[az]["sequences"] = {k: list(v) for k, v in SEQUENCES.items()}

    def save(az: float) -> None:
        (out / f"a{int(round(az)):03d}" / "raw.json").write_text(json.dumps(metas[az], indent=1))

    def vec(v: Vector) -> list[float]:
        return [round(float(c), 6) for c in v]

    model.pose(POSES[ARM_HAND_POSE])  # reference forearm roll for the reach levels
    for name in [n for n in names if n in ARM_LEVELS]:
        up = upper_arm_dir(ARM_LEVELS[name])
        model.full_arm(True)
        model.pose(POSES[ARM_HAND_POSE], upper=up)
        for objs in model.accessories.values():
            for o in objs:
                o.hide_render = True
        w = model.world
        shoulder, elbow, wrist = w("upperarm01.R"), w("lowerarm01.R"), w("wrist.R")
        cut = shoulder + (elbow - shoulder) * ARM_CUT
        for az in azimuths:
            set_light(az)
            tilt_camera(cam, model, tilt, az, TILT_ARM_PX_PER_UNIT)
            d = out / f"a{int(round(az)):03d}"
            render(d / f"{name}.beauty.png")
            metas[az]["arms"][name] = {
                "size": [scene.render.resolution_x, scene.render.resolution_y],
                "bend_deg": ARM_LEVELS[name],
                "px_per_unit": TILT_ARM_PX_PER_UNIT,
                "proj": projection(cam),
                "wrist": project(cam, wrist),
                "elbow": project(cam, elbow),
                "shoulder": project(cam, shoulder),
                "arm_cut": project(cam, cut),
                "world": {"wrist": vec(wrist), "elbow": vec(elbow), "shoulder": vec(shoulder)},
            }
            save(az)
        model.full_arm(False)
        print("tilted arm done", name)
    for name in [n for n in names if n not in ARM_LEVELS]:
        model.pose(POSES[name])
        model.build_accessories()
        anchors = _pose_anchors(model)

        def show_acc(which: str | None) -> None:
            for k, objs in model.accessories.items():
                for o in objs:
                    o.hide_render = k != which

        for az in azimuths:
            set_light(az)
            tilt_camera(cam, model, tilt, az, TILT_PX_PER_UNIT)
            d = out / f"a{int(round(az)):03d}"
            show_acc(None)
            mats[0], mats[model.nail_slot] = model.skin_mat, model.nail_natural
            render(d / f"{name}.beauty.png")
            mats[0], mats[model.nail_slot] = holdout, white_polish
            render(d / f"{name}.nails.png")
            mats[model.nail_slot] = tip_mat
            render(d / f"{name}.nailtip.png")
            mats[model.nail_slot] = holdout
            for acc in ACCESSORIES:
                show_acc(acc)
                render(d / f"{name}.acc_{acc}.png")
            mats[0], mats[model.nail_slot] = model.skin_mat, model.nail_natural
            show_acc(None)
            metas[az]["poses"][name] = {
                "size": [scene.render.resolution_x, scene.render.resolution_y],
                "proj": projection(cam),
                **{k: project(cam, v) for k, v in anchors.items()},
                "world": {k: vec(v) for k, v in anchors.items()},
            }
            save(az)
        print("tilted pose done", name)


def main() -> None:
    out, poses, tilt, n_az = _args()
    out.mkdir(parents=True, exist_ok=True)
    model = HandModel()
    cam = setup_scene()
    enable_passes()
    holdout = _holdout()
    white_polish = _principled("polish_white", (0.92, 0.92, 0.92), 0.15, coat=0.8)
    tip_mat = _emission_from_attribute("nail_tip", "nail_tip")
    mats = model.body.data.materials
    if tilt is not None:
        render_tilted(model, cam, out, poses, tilt, n_az)
        return
    meta = {"px_per_unit": PX_PER_UNIT, "poses": {}}
    raw_path = out / "raw.json"
    if raw_path.exists():
        meta = json.loads(raw_path.read_text())
    meta.setdefault("arms", {})
    for name in [p for p in poses if p in ARM_LEVELS]:
        render_arm(model, cam, name, out, meta)
        raw_path.write_text(json.dumps(meta, indent=1))
        print("arm done", name, meta["arms"][name]["size"])
    meta["sequences"] = {k: list(v) for k, v in SEQUENCES.items()}
    for name in [p for p in poses if p not in ARM_LEVELS]:
        model.pose(POSES[name])
        model.build_accessories()
        frame_camera(cam, model)

        def show_acc(which: str | None) -> None:
            for k, objs in model.accessories.items():
                for o in objs:
                    o.hide_render = k != which

        # beauty
        show_acc(None)
        mats[0], mats[model.nail_slot] = model.skin_mat, model.nail_natural
        render_with_passes(out / f"{name}.beauty.png", out / f"{name}.passes.npz")
        # nails: white polish, skin held out
        mats[0], mats[model.nail_slot] = holdout, white_polish
        render(out / f"{name}.nails.png")
        mats[model.nail_slot] = tip_mat
        render(out / f"{name}.nailtip.png")
        # accessories over a held-out hand
        mats[model.nail_slot] = holdout
        for acc in ACCESSORIES:
            show_acc(acc)
            render_with_passes(out / f"{name}.acc_{acc}.png", out / f"{name}.acc_{acc}.passes.npz")
        mats[0], mats[model.nail_slot] = model.skin_mat, model.nail_natural
        show_acc(None)

        w = model.world
        pinch = (w("finger1-3.R", True) + w("finger2-3.R", True)) / 2
        web = (w("finger1-1.R") + w("finger2-1.R")) / 2
        ua0, ua1 = w("upperarm02.R"), w("upperarm02.R", True)
        meta["poses"][name] = {
            "size": [bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y],
            "fingertip": project(cam, pinch),
            "thread_exit": project(cam, web),
            "wrist": project(cam, w("wrist.R")),
            "elbow": project(cam, w("lowerarm01.R")),
            "upper_arm_cut": project(cam, ua0 + (ua1 - ua0) * 0.45),
            "index_knuckle": project(cam, w("finger2-1.R")),
            "pinky_knuckle": project(cam, w("finger5-1.R")),
            "light_dir": list(LIGHT_DIR),
            "cam_x": [1.0, 0.0, 0.0],
            "cam_y": [0.0, 1.0, 0.0],
            "pinch_height": pinch.z - min(w("finger2-3.R", True).z, w("finger1-3.R", True).z),
        }
        raw_path.write_text(json.dumps(meta, indent=1))
        print("pose done", name, meta["poses"][name]["size"])
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "hand.blend"))


if __name__ == "__main__":
    main()
