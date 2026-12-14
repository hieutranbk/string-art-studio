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
and raw.json with the projected anchor points. `pack_hand_sprites.py` (project venv) turns these into
the runtime sprite set in assets/hands/.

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
UPPER_ARM_DIR = (0.0, 1.0, -0.22)
LIGHT_DIR = (0.45, -0.55, -1.0)  # world direction the sun light travels (from the upper left)
# one shared forearm for every pose: the arm part of all sprites coincides, only the hand differs, so
# the renderer can anchor sprites on the arm and cross-fade poses without a double arm (task 3.3)
FOREARM_DIR = (-0.30, 1.0, -0.12)
SPREAD = {2: 4.0, 3: 0.0, 4: -5.0, 5: -10.0}  # local Z on the proximal phalanx, degrees

# ----------------------------------------------------------------------------- accessories

ACCESSORIES = ("silver_chain", "gold_bangle", "pearl_beads", "red_string", "ring")


def _args() -> tuple[Path, list[str]]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("usage: blender -b --python blender_hand.py -- <raw_out_dir> [pose ...]")
    return Path(argv[0]).resolve(), (argv[1:] or list(POSES))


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
        keep = self.body.vertex_groups.new(name="keep_arm")
        names = {g.index: g.name for g in self.body.vertex_groups}
        for v in self.body.data.vertices:
            w = sum(
                g.weight
                for g in v.groups
                if names[g.group].endswith(".R")
                and (names[g.group] in ARM_BONES or names[g.group].startswith(ARM_GROUPS_PREFIX))
            )
            if w > 0.5:
                keep.add([v.index], 1.0, "REPLACE")
        m = self.body.modifiers.new("keep_arm", "MASK")
        m.vertex_group = "keep_arm"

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

    def pose(self, spec: dict) -> None:
        self.reset_pose()
        self.aim("upperarm01.R", UPPER_ARM_DIR)
        self.aim("upperarm02.R", UPPER_ARM_DIR)
        self.aim("lowerarm01.R", FOREARM_DIR)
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
        if isinstance(thumb, str):
            back = Vector((0, 0, 1))
            if thumb == "index_tip":
                target = self.world("finger2-3.R", True)
            elif thumb == "index_mid":
                target = self.world("finger2-2.R")
            else:  # relaxed thumb resting beside the index finger
                side = (self.world("metacarpal1.R", True) - self.world("metacarpal4.R", True)).normalized()
                target = self.world("finger2-1.R", True) + side * 0.016 - back * 0.004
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


def frame_camera(cam: bpy.types.Object, model: HandModel, margin: float = 0.03) -> None:
    deps = bpy.context.evaluated_depsgraph_get()
    ev = model.body.evaluated_get(deps)
    mesh = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in mesh.vertices]
    ev.to_mesh_clear()
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    w, h = x1 - x0, y1 - y0
    scene = bpy.context.scene
    scene.render.resolution_x = int(round(w * PX_PER_UNIT))
    scene.render.resolution_y = int(round(h * PX_PER_UNIT))
    scene.render.resolution_percentage = 100
    cam.data.ortho_scale = max(w, h)
    cam.location = ((x0 + x1) / 2, (y0 + y1) / 2, max(zs) + 1.0)
    cam.rotation_euler = (0, 0, 0)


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


def main() -> None:
    out, poses = _args()
    out.mkdir(parents=True, exist_ok=True)
    model = HandModel()
    cam = setup_scene()
    enable_passes()
    holdout = _holdout()
    white_polish = _principled("polish_white", (0.92, 0.92, 0.92), 0.15, coat=0.8)
    tip_mat = _emission_from_attribute("nail_tip", "nail_tip")
    mats = model.body.data.materials
    meta = {"px_per_unit": PX_PER_UNIT, "poses": {}}
    raw_path = out / "raw.json"
    if raw_path.exists():
        meta = json.loads(raw_path.read_text())
    for name in poses:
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
            "pinch_height": pinch.z - min(w("finger2-3.R", True).z, w("finger1-3.R", True).z),
        }
        raw_path.write_text(json.dumps(meta, indent=1))
        print("pose done", name, meta["poses"][name]["size"])
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "hand.blend"))


if __name__ == "__main__":
    main()
