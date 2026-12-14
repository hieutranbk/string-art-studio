"""Pack raw Blender hand renders into the runtime sprite set (docs/04 §5.2).

    python scripts/hands/pack_hand_sprites.py <raw_dir> assets/hands/young_female

Input: the files written by `blender_hand.py` (<pose>.beauty/.nails/.nailtip/.acc_*.png + raw.json).
Output (all PNG straight alpha, sRGB):
  <pose>.png               hand + arm, cut across the upper arm at the bottom edge; with reach levels
                           (task 5.9) only the hand and the wrist half of the forearm, faded out
                           along the forearm (FOREARM_FADE) over the arm layer drawn below it
  arm_<k>.png              reach level k: the arm from the forearm (ARM_FROM) up to the shoulder cut,
                           leaving through the bottom edge (task 5.9)
  <pose>.nails.png         R = polish shading (white gloss render), G = French-tip mask,
                           B = finger id (51 * (1..5), thumb..little finger), A = nail coverage
  <pose>.<accessory>.png   accessory layer, cropped; `offset` in hands.json places it on the hand
  <layer>.albedo.png / .normal.png / .surface.png   relighting maps of the pose and of every
                           accessory layer (format: `stringart.render.relight`), from the
                           `*.passes.npz` render passes (task 5.7)
  hands.json               v2: anchors in sprite pixels (see `stringart.render.hand.HandPose`),
                           `relightable`, per-material `shading` coefficients fitted here;
                           v3 (task 5.9): + `arms` (reach levels) and `sequences` (finger frames)

Tilted views (task 5.10):

    python scripts/hands/pack_hand_sprites.py --tilt <raw_root> <out_root> <top_down_set_dir>

packs every <raw_root>/a<deg>/ (written by `blender_hand.py --tilt`) into <out_root>/a<deg>/ (layered
v3 sets without relighting maps; the light is baked relative to the camera) and writes
<out_root>/views.json. Every pose and arm gets `ground`: the 2x3 affine taking a pixel of the top-down
sprite of the same name (on the table plane through the lowest fingertip, world z = `z0`) to its
pixel in the tilted sprite; the renderer warps the tilted sprite with
camera o placement o ground^-1, which is exact on that plane. `lift`: the height of the anchors above
that plane, in top-down px; the renderer moves the raised anchors to their true perspective position.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from stringart.generator.darkness import linear_to_srgb, srgb_to_linear
from stringart.render.relight import (
    NORMAL_BLUR_PX,
    RelightMaps,
    ShadingModel,
    encode_normals,
    fit_shading,
    shade,
    unit,
)

PAD = 4
FIT_SAMPLES = 400_000  # pixels per material for the shading fit
# task 5.9, positions along the forearm as a fraction wrist (0) -> elbow (1): the hand layer fades out
# over FOREARM_FADE, the arm layer starts at ARM_FROM (under the hand layer's opaque part)
FOREARM_FADE = (0.35, 0.5)
ARM_FROM = 0.30


def _load(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"))


def _bbox(alpha: np.ndarray, thr: int = 0) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(alpha > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


class Passes:
    """Render passes of one layer (`*.passes.npz` from blender_hand.py), un-premultiplied."""

    def __init__(
        self,
        path: Path,
        blur_px: float = NORMAL_BLUR_PX,
        cam_x: tuple[float, float, float] = (1.0, 0.0, 0.0),
        cam_y: tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> None:
        """`cam_x` / `cam_y`: world directions of the image x / up axes (rolled arm cameras)."""
        d = np.load(path)
        a = d["Combined"][..., 3].astype(np.float32)
        self.alpha = a
        inv = np.where(a > 1e-4, 1.0 / np.maximum(a, 1e-4), 0.0)[..., None]
        self.albedo = np.clip(d["Diffuse Color"].astype(np.float32) * inv, 0.0, 1.0)
        self.spec = np.clip(d["Glossy Color"].astype(np.float32) * inv, 0.0, 1.0)
        self.ao = np.clip(d["Ambient Occlusion"][..., 0].astype(np.float32) * inv[..., 0], 0.0, 1.0)
        # Position is not premultiplied and is unreliable on edge pixels: take it on solid pixels and
        # fill the edges from their solid neighbours
        solid = (a >= 0.99).astype(np.float32)
        z = d["Position"][..., 2].astype(np.float32) * solid
        num = cv2.GaussianBlur(z, (0, 0), 2.0)
        den = cv2.GaussianBlur(solid, (0, 0), 2.0)
        self.z = np.where(solid > 0, z, num / np.maximum(den, 1e-6))
        # world (x right, y up, z to camera) -> sprite (x right, y down, z to camera); masked blur
        rot = np.array([cam_x, [-v for v in cam_y], [0.0, 0.0, 1.0]], np.float32)
        n = d["Normal"].astype(np.float32) @ rot.T
        w = np.clip(a, 0.0, 1.0)
        nb = cv2.GaussianBlur(n * w[..., None], (0, 0), blur_px) if blur_px > 0 else n * w[..., None]
        nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-6)
        self.normal = nb


def relight_maps(
    ps: Passes, ys: slice, xs: slice, coverage: np.ndarray, z_ref: float, px_per_unit: float
) -> tuple[RelightMaps, float]:
    """Encode the cropped passes; returns the maps and the height range in pixels."""
    a = coverage
    on = a > 0
    albedo = np.clip(np.rint(linear_to_srgb(ps.albedo[ys, xs]) * 255), 0, 255).astype(np.uint8)
    spec = np.clip(np.rint(np.sqrt(ps.spec[ys, xs]) * 255), 0, 255).astype(np.uint8)
    ao = np.clip(np.rint(ps.ao[ys, xs] * 255), 0, 255).astype(np.uint8)
    height = np.maximum((ps.z[ys, xs] - z_ref) * px_per_unit, 0.0)
    solid = a >= 128
    top = float(height[solid].max()) if solid.any() else 0.0
    scale = max(top / 255.0, 1e-3)
    hcode = np.clip(np.rint(height / scale), 0, 255).astype(np.uint8)
    maps = RelightMaps(
        albedo=np.dstack([albedo, a]),
        normal=np.dstack([encode_normals(ps.normal[ys, xs]), hcode]),
        surface=np.dstack([spec, ao]),
        height_scale=round(scale, 5),
    )
    for arr in (maps.albedo, maps.normal, maps.surface):
        arr[~on] = 0
    return maps, top


def save_maps(out: Path, stem: str, maps: RelightMaps) -> dict:
    files = {}
    for key in ("albedo", "normal", "surface"):
        fname = f"{stem}.{key}.png"
        Image.fromarray(getattr(maps, key)).save(out / fname, optimize=True)
        files[key] = fname
    return {**files, "height_scale": maps.height_scale}


class FitData:
    """Opaque pixels of one material across poses: decoded maps + the beauty colour (linear)."""

    def __init__(self) -> None:
        self.parts: list[tuple[np.ndarray, ...]] = []

    def add(self, maps: RelightMaps, beauty: np.ndarray) -> None:
        sel = (beauty[..., 3] >= 250) & (maps.albedo[..., 3] >= 250)
        self.parts.append(
            (
                maps.albedo_linear()[sel],
                maps.specular_linear()[sel],
                maps.normals()[sel],
                maps.ao()[sel],
                srgb_to_linear(beauty[..., :3][sel].astype(np.float32) / 255.0),
            )
        )

    def fit(self, light: np.ndarray, rng: np.random.Generator) -> ShadingModel:
        cols = [np.concatenate(c) for c in zip(*self.parts, strict=True)]
        n = len(cols[0])
        if n > FIT_SAMPLES:
            idx = rng.choice(n, FIT_SAMPLES, replace=False)
            cols = [c[idx] for c in cols]
        return fit_shading(*cols, light=light)


def sprite_light(light_world: list[float], cam_x: list[float], cam_y: list[float]) -> np.ndarray:
    """World light travel direction -> sprite space, towards the light."""
    lw = -np.asarray(light_world, float)
    return unit((lw @ np.asarray(cam_x), -(lw @ np.asarray(cam_y)), lw[2]))


def forearm_t(shape: tuple[int, int], wrist: list[float], elbow: list[float]) -> np.ndarray:
    """Position of every pixel along the forearm: 0 at the wrist, 1 at the elbow."""
    h, w = shape
    d = np.subtract(elbow, wrist)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return ((xs - wrist[0]) * d[0] + (ys - wrist[1]) * d[1]) / float(d @ d)


def _fade(alpha: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(alpha.astype(np.float32) * f), 0, 255).astype(np.uint8)


def pack_pose(
    raw: Path,
    out: Path,
    name: str,
    m: dict,
    accessories: list[str],
    fits: dict[str, FitData],
    px_per_unit: float,
    layered: bool = False,
) -> dict:
    """One pose; `layered`: hand layer over the reach-level arms (faded along the forearm)."""
    beauty = _load(raw / f"{name}.beauty.png")
    fade = np.ones(beauty.shape[:2], np.float32)
    if layered:
        t = forearm_t(beauty.shape[:2], m["wrist"], m["elbow"])
        a0, a1 = FOREARM_FADE
        fade = np.clip((a1 - t) / (a1 - a0), 0.0, 1.0)
        solid = beauty[..., 3] > 128
        band = solid & (np.abs(t - ARM_FROM) < 0.01)
        arm_width = int(round(float(band.sum()) / (0.02 * math.dist(m["wrist"], m["elbow"]))))
        beauty[..., 3] = _fade(beauty[..., 3], fade)
        cut = beauty.shape[0]
    else:
        cut = int(math.floor(m["upper_arm_cut"][1]))
    beauty, fade = beauty[:cut], fade[:cut]
    x0, y0, x1, y1 = _bbox(beauty[..., 3])
    x0, y0, x1 = max(x0 - PAD, 0), max(y0 - PAD, 0), min(x1 + PAD, beauty.shape[1])
    if layered:
        cut = min(y1 + PAD, cut)
        beauty = beauty[:cut]
        fade = fade[:cut]
    hand = beauty[y0:, x0:x1].copy()
    if layered:
        w_ex, e_ex = np.asarray(m["wrist"]), np.asarray(m["elbow"])
        ex = w_ex + (e_ex - w_ex) * FOREARM_FADE[1] - (x0, y0)
        exit_pt, exit_width = [round(float(ex[0]), 2), round(float(ex[1]), 2)], arm_width
    else:
        last = hand[-1, :, 3]
        cols = np.nonzero(last > 128)[0]
        if len(cols) < 10 or (np.diff(cols) > 1).any():
            raise ValueError(f"{name}: the cut row is not a single arm cross-section")
        exit_pt, exit_width = [round(float(cols.mean()), 2), float(hand.shape[0] - 1)], int(len(cols))
    Image.fromarray(hand).save(out / f"{name}.png", optimize=True)
    ys, xs = slice(y0, cut), slice(x0, x1)
    relight, top, z_ref = None, None, 0.0
    if (raw / f"{name}.passes.npz").is_file():
        passes = Passes(raw / f"{name}.passes.npz")
        z_ref = float(passes.z[:cut][passes.alpha[:cut] >= 0.99].min())
        maps, top = relight_maps(passes, ys, xs, hand[..., 3], z_ref, px_per_unit)
        relight = save_maps(out, name, maps)
        fits.setdefault("hand", FitData()).add(maps, hand)

    def shift(p: list[float]) -> list[float]:
        return [round(p[0] - x0, 2), round(p[1] - y0, 2)]

    # nails: shading + tip + finger id + coverage, cropped
    nails = _load(raw / f"{name}.nails.png")[:cut, x0:x1][y0:]
    tip = _load(raw / f"{name}.nailtip.png")[:cut, x0:x1][y0:]
    cov = nails[..., 3]
    shade = (nails[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722])).clip(0, 255)
    fid_lin = _srgb_to_linear(tip[..., 1].astype(np.float32) / 255.0)
    fid = np.clip(np.rint(fid_lin / 0.2), 0, 5).astype(np.uint8)
    packed = np.dstack([shade.astype(np.uint8), tip[..., 0], (fid * 51).astype(np.uint8), cov])
    packed[cov == 0] = 0
    nb = _bbox(cov)
    nail_info = None
    if nb is not None:
        nx0, ny0, nx1, ny1 = nb
        Image.fromarray(packed[ny0:ny1, nx0:nx1]).save(out / f"{name}.nails.png", optimize=True)
        nail_info = {"file": f"{name}.nails.png", "offset": [nx0, ny0]}

    acc_info = {}
    for acc in accessories:
        img = _load(raw / f"{name}.acc_{acc}.png")[:cut]
        img[..., 3] = _fade(img[..., 3], fade)
        img = img[:, x0:x1][y0:]
        b = _bbox(img[..., 3])
        if b is None:
            continue
        ax0, ay0, ax1, ay1 = b
        layer = img[ay0:ay1, ax0:ax1]
        Image.fromarray(layer).save(out / f"{name}.{acc}.png", optimize=True)
        acc_info[acc] = {"file": f"{name}.{acc}.png", "offset": [ax0, ay0]}
        acc_passes = raw / f"{name}.acc_{acc}.passes.npz"
        if acc_passes.is_file():
            aps = Passes(acc_passes, blur_px=0.0)
            sy = slice(y0 + ay0, y0 + ay1)
            sx = slice(x0 + ax0, x0 + ax1)
            amaps, _ = relight_maps(aps, sy, sx, layer[..., 3], z_ref, px_per_unit)
            acc_info[acc]["relight"] = save_maps(out, f"{name}.{acc}", amaps)
            fits.setdefault(acc, FitData()).add(amaps, layer)

    h, w = hand.shape[:2]
    tipp = shift(m["fingertip"])
    ik, pk = shift(m["index_knuckle"]), shift(m["pinky_knuckle"])
    return {
        "file": f"{name}.png",
        "size": [w, h],
        "fingertip": tipp,
        "thread_exit": shift(m["thread_exit"]),
        "wrist": shift(m["wrist"]),
        "arm_exit": exit_pt,
        "arm_exit_width": exit_width,
        **({"elbow": shift(m["elbow"])} if layered else {}),
        "arm_direction_deg": round(math.degrees(math.atan2(exit_pt[1] - tipp[1], exit_pt[0] - tipp[0])), 2),
        "hand_width_px": round(1.35 * math.dist(ik, pk), 2),
        "height_range_px": None if top is None else round(top, 1),
        "nails": nail_info,
        "accessories": acc_info,
        "relight": relight,
        "crop": [x0, y0],
    }


def pack_arm(raw: Path, out: Path, name: str, m: dict, hand_ppu: float) -> tuple[dict, RelightMaps]:
    """Reach level `name`: the arm from ARM_FROM along the forearm to the shoulder cut (bottom edge)."""
    beauty = _load(raw / f"{name}.beauty.png")
    t = forearm_t(beauty.shape[:2], m["wrist"], m["elbow"])
    beauty[..., 3] = _fade(beauty[..., 3], np.clip((t - ARM_FROM) * 50.0 + 1.0, 0.0, 1.0))
    cut = int(math.floor(m["arm_cut"][1]))
    beauty = beauty[:cut]
    x0, y0, x1, _ = _bbox(beauty[..., 3])
    x0, y0, x1 = max(x0 - PAD, 0), max(y0 - PAD, 0), min(x1 + PAD, beauty.shape[1])
    arm = beauty[y0:, x0:x1].copy()
    cols = np.nonzero(arm[-1, :, 3] > 128)[0]
    if len(cols) < 10 or (np.diff(cols) > 1).any():
        raise ValueError(f"{name}: the cut row is not a single arm cross-section")
    Image.fromarray(arm).save(out / f"{name}.png", optimize=True)
    ppu = float(m["px_per_unit"])
    passes = Passes(raw / f"{name}.passes.npz", NORMAL_BLUR_PX * ppu / hand_ppu, m["cam_x"], m["cam_y"])
    z_ref = float(passes.z[:cut][passes.alpha[:cut] >= 0.99].min())
    maps, top = relight_maps(passes, slice(y0, cut), slice(x0, x1), arm[..., 3], z_ref, ppu)
    light = sprite_light(m["light_dir"], m["cam_x"], m["cam_y"])

    def shift(p: list[float]) -> list[float]:
        return [round(p[0] - x0, 2), round(p[1] - y0, 2)]

    h, w = arm.shape[:2]
    return {
        "file": f"{name}.png",
        "size": [w, h],
        "bend_deg": m["bend_deg"],
        "wrist": shift(m["wrist"]),
        "elbow": shift(m["elbow"]),
        "shoulder": shift(m["shoulder"]),
        "arm_exit": [round(float(cols.mean()), 2), float(h - 1)],
        "arm_exit_width": int(len(cols)),
        "light_dir": [round(float(v), 5) for v in light],
        "height_range_px": round(top, 1),
        "relight": save_maps(out, name, maps),
    }, maps


TILT_ARM_CUT = 0.4  # tilted arms end this fraction of the upper arm before the shoulder (the open
# mesh end around the shoulder joint shows from the tilted views)


def pack_tilted_arm(raw: Path, out: Path, name: str, m: dict) -> dict:
    """Reach level `name` seen tilted: from ARM_FROM along the forearm to the shoulder cut, rotated so
    that the upper arm leaves through the bottom edge (cut across), like the top-down arms; the
    renderer extends it past that edge. `pre`: 3x3 raw render px -> packed px."""
    beauty = _load(raw / f"{name}.beauty.png")
    h, w = beauty.shape[:2]
    t = forearm_t((h, w), m["wrist"], m["elbow"])
    beauty[..., 3] = _fade(beauty[..., 3], np.clip((t - ARM_FROM) * 50.0 + 1.0, 0.0, 1.0))
    e, sh = np.asarray(m["elbow"], float), np.asarray(m["shoulder"], float)
    cut = sh + (e - sh) * TILT_ARM_CUT
    d = sh - e
    a = math.pi / 2 - math.atan2(d[1], d[0])  # turn elbow -> shoulder to +y (down)
    c, s_ = math.cos(a), math.sin(a)
    rot = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ rot.T
    lo = corners[:, :2].min(axis=0)
    rot[:2, 2] = -lo
    size = tuple(int(math.ceil(v)) for v in corners[:, :2].max(axis=0) - lo)
    pm = beauty.astype(np.float32)
    pm[..., :3] *= pm[..., 3:4] / 255.0  # rotate premultiplied (no dark fringes)
    r = cv2.warpAffine(pm, rot[:2], size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    al = r[..., 3:4]
    r[..., :3] = np.where(al > 0, r[..., :3] * 255.0 / np.maximum(al, 1e-6), 0.0)
    img = np.clip(np.rint(r), 0, 255).astype(np.uint8)
    cut_y = int(math.floor((rot @ [*cut, 1.0])[1]))
    img = img[: cut_y + 1]
    x0, y0, x1, _ = _bbox(img[..., 3])
    x0, y0, x1 = max(x0 - PAD, 0), max(y0 - PAD, 0), min(x1 + PAD, img.shape[1])
    arm = img[y0:, x0:x1].copy()
    cols = np.nonzero(arm[-1, :, 3] > 128)[0]
    if len(cols) < 10 or (np.diff(cols) > 1).any():
        raise ValueError(f"{raw.name}/{name}: the cut row is not a single arm cross-section")
    Image.fromarray(arm).save(out / f"{name}.png", optimize=True)
    pre = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]]) @ rot

    def tr(p: list[float]) -> list[float]:
        q = pre @ [p[0], p[1], 1.0]
        return [round(float(q[0]), 2), round(float(q[1]), 2)]

    return {
        "file": f"{name}.png",
        "size": [arm.shape[1], arm.shape[0]],
        "bend_deg": m["bend_deg"],
        "wrist": tr(m["wrist"]),
        "elbow": tr(m["elbow"]),
        "shoulder": tr(m["shoulder"]),
        "arm_exit": [round(float(cols.mean()), 2), float(arm.shape[0] - 1)],
        "arm_exit_width": int(len(cols)),
        "light_dir": [0.0, 0.0, 1.0],
        "pre": pre,
    }


def _fit_affine(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares 2x3 affine src -> dst (N >= 3 points) and its max residual."""
    a = np.hstack([src, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(a, dst, rcond=None)
    m = sol.T
    res = float(np.abs(a @ sol - dst).max())
    return m, res


def ground_affine(
    world: dict[str, list[float]],
    top_px: dict[str, list[float]],
    proj: list[list[float]],
    z0: float,
    pre: np.ndarray,
) -> tuple[list[list[float]], float, dict[str, float]]:
    """2x3 affine top-down sprite px -> tilted sprite px on the plane z = z0, the fit residual of the
    top-down anchors (px) and every anchor's height above that plane in top-down px (`lift`). `pre`:
    3x3 raw tilted render px -> packed sprite px (crop, rotation)."""
    keys = [k for k in top_px if k in world]
    wxy = np.array([world[k][:2] for k in keys], float)
    tpx = np.array([top_px[k] for k in keys], float)
    a, res = _fit_affine(wxy, tpx)  # world xy -> top px (orthographic: exact)
    inv = np.linalg.inv(a[:, :2])
    p = np.asarray(proj, float)  # world -> raw tilted px
    lin = p[:, :2] @ inv
    off = p[:, :2] @ (-inv @ a[:, 2]) + p[:, 2] * z0 + p[:, 3]
    g = (pre @ np.vstack([np.hstack([lin, off[:, None]]), [0.0, 0.0, 1.0]]))[:2]
    ppu = float(np.sqrt(abs(np.linalg.det(a[:, :2]))))  # top-down px per world unit
    lift = {k: round((world[k][2] - z0) * ppu, 3) for k in keys}
    return [[round(float(v), 6) for v in row] for row in g], res, lift


def _shift(crop: list[int]) -> np.ndarray:
    return np.array([[1.0, 0.0, -crop[0]], [0.0, 1.0, -crop[1]], [0.0, 0.0, 1.0]])


def pack_tilted(raw_root: Path, out_root: Path, top_dir: Path) -> None:
    """Task 5.10: pack every azimuth of a tilted render (see the module docstring)."""
    top = json.loads((top_dir / "hands.json").read_text())
    dirs = sorted(d for d in raw_root.iterdir() if d.is_dir() and (d / "raw.json").is_file())
    metas = {d.name: json.loads((d / "raw.json").read_text()) for d in dirs}
    z0 = min(pm["world"]["fingertip"][2] for m in metas.values() for pm in m["poses"].values())
    views = []
    worst = 0.0
    for d in dirs:
        meta = metas[d.name]
        out = out_root / d.name
        out.mkdir(parents=True, exist_ok=True)
        accessories = sorted({p.name.split(".acc_")[1][:-4] for p in d.glob("*.acc_*.png")})
        ppu = float(meta["px_per_unit"])
        poses = {}
        for name, m in meta["poses"].items():
            info = pack_pose(d, out, name, m, accessories, {}, ppu, layered=True)
            tp = top["poses"][name]
            g, res, lift = ground_affine(
                m["world"],
                {k: tp[k] for k in ("fingertip", "thread_exit", "wrist", "elbow")},
                m["proj"],
                z0,
                _shift(info.pop("crop")),
            )
            worst = max(worst, res)
            poses[name] = {**info, "ground": g, "lift": lift}
        arms = {}
        for name, m in sorted(meta["arms"].items()):
            info = pack_tilted_arm(d, out, name, m)
            ta = top["arms"][name]
            anchors = {k: ta[k] for k in ("wrist", "elbow", "shoulder")}
            g, res, lift = ground_affine(m["world"], anchors, m["proj"], z0, info.pop("pre"))
            worst = max(worst, res)
            arms[name] = {**info, "ground": g, "lift": lift}
        info = {
            "version": 3,
            "name": f"{out_root.name}/{d.name}",
            "hand": "right",
            "source": top["source"],
            "license": top["license"],
            "light_from": "upper-left",
            "accessories": accessories,
            "relightable": False,
            "view": {"tilt_deg": meta["tilt_deg"], "azimuth_deg": meta["azimuth_deg"]},
            "poses": poses,
            "arms": arms,
            "sequences": meta["sequences"],
        }
        (out / "hands.json").write_bytes((json.dumps(info, indent=1) + "\n").encode("utf-8"))
        views.append({"dir": d.name, "azimuth_deg": meta["azimuth_deg"]})
        print(f"{d.name}: {len(poses)} poses, {len(arms)} arms")
    tilt = next(iter(metas.values()))["tilt_deg"]
    vj = {"version": 1, "tilt_deg": tilt, "z0": round(z0, 6), "views": views}
    (out_root / "views.json").write_bytes((json.dumps(vj, indent=1) + "\n").encode("utf-8"))
    total = sum(p.stat().st_size for p in out_root.rglob("*.png"))
    print(f"{len(views)} views, {total / 1e6:.1f} MB -> {out_root}; top-down anchor fit {worst:.3f} px")


def check_relight(out: Path, info: dict, light: tuple[float, float, float]) -> dict[str, float]:
    """Mean |relit - beauty| * 255 per layer (opaque pixels), relit with the original light."""
    from stringart.render.relight import shading_from_json

    sh = info["shading"]
    errs = {}
    for name, pose in info["poses"].items():
        layers = [("hand", pose["file"], pose["relight"])]
        layers += [
            (acc, la["file"], la["relight"]) for acc, la in pose["accessories"].items() if "relight" in la
        ]
        for mat, file, rl in layers:
            model = shading_from_json(sh["hand"] if mat == "hand" else sh["accessories"][mat])
            maps = RelightMaps(
                *(_load(out / rl[k]) for k in ("albedo", "normal", "surface")), rl["height_scale"]
            )
            beauty = _load(out / file)
            relit = shade(maps, model, light)
            sel = beauty[..., 3] >= 250
            errs[f"{name}/{mat}"] = float(
                np.abs(relit[..., :3].astype(np.float32) - beauty[..., :3])[sel].mean()
            )
    for name, arm in info.get("arms", {}).items():
        rl = arm["relight"]
        maps = RelightMaps(*(_load(out / rl[k]) for k in ("albedo", "normal", "surface")), rl["height_scale"])
        beauty = _load(out / arm["file"])
        relit = shade(maps, shading_from_json(sh["hand"]), tuple(arm["light_dir"]))
        sel = beauty[..., 3] >= 250
        errs[f"{name}/arm"] = float(np.abs(relit[..., :3].astype(np.float32) - beauty[..., :3])[sel].mean())
    return errs


def main() -> None:
    if sys.argv[1] == "--tilt":
        pack_tilted(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((raw / "raw.json").read_text())
    accessories = sorted({p.name.split(".acc_")[1][:-4] for p in raw.glob("*.acc_*.png")})
    fits: dict[str, FitData] = {}
    ppu = float(meta["px_per_unit"])
    layered = bool(meta.get("arms"))
    poses = {
        name: pack_pose(raw, out, name, m, accessories, fits, ppu, layered)
        for name, m in meta["poses"].items()
    }
    for p in poses.values():
        p.pop("crop")
    arms = {name: pack_arm(raw, out, name, m, ppu)[0] for name, m in sorted(meta.get("arms", {}).items())}
    # light direction: world travel direction (x right, y up) -> sprite space towards the light
    lw = next(iter(meta["poses"].values()))["light_dir"]
    light = tuple(float(v) for v in np.round(unit((-lw[0], lw[1], -lw[2])), 5))
    rng = np.random.default_rng(0)
    models = {mat: fd.fit(np.array(light), rng) for mat, fd in fits.items()}
    info = {
        "version": 3 if layered else 2,
        "name": out.name,
        "hand": "right",
        "source": "MakeHuman / MPFB2 (CC0), rendered by scripts/hands/blender_hand.py",
        "license": "CC0-1.0",
        "light_from": "upper-left",
        "accessories": accessories,
        "relightable": True,
        "shading": {
            "light_dir": list(light),
            "normal_blur_px": NORMAL_BLUR_PX,
            "hand": models["hand"].to_json(),
            "accessories": {k: v.to_json() for k, v in sorted(models.items()) if k != "hand"},
        },
        "poses": poses,
    }
    if layered:
        info["arms"] = arms
        info["sequences"] = meta["sequences"]
    for mat, model in sorted(models.items()):
        print(f"shading {mat}: shininess {model.shininess:g}, fit error {model.fit_error:.2f}/255")
    (out / "hands.json").write_bytes((json.dumps(info, indent=1) + "\n").encode("utf-8"))
    total = sum(p.stat().st_size for p in out.glob("*.png"))
    n_png = len(list(out.glob("*.png")))
    print(f"{len(poses)} poses, {len(arms)} arms, {n_png} png, {total / 1e6:.1f} MB -> {out}")
    for key, err in check_relight(out, info, light).items():
        print(f"relight check {key}: {err:.2f}/255")


if __name__ == "__main__":
    main()
