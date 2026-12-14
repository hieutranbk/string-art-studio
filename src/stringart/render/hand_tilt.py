"""Hand sprites for 3/4 tilted views (task 5.10, docs/04 §5.2, §6.1).

A tilted set (`assets/hands/<model>/tilt<deg>/`, written by `pack_hand_sprites.py --tilt`) holds one
layered v3 sprite set per camera azimuth (`views.json` lists them). The light is baked relative to the
camera (it turns with the azimuth in Blender), so there is no relighting: the light on the hand stays
where the scene's light is on screen whatever the hand's heading.

Every pose / arm of a view has `ground`: the affine taking a pixel of the top-down sprite of the same
name, on the table plane, to its pixel in the tilted sprite. The hand is placed exactly as in a
top-down scene (`HandRig.place` on the plane canvas, reach levels and all); a top-down layer drawn with
the placement M (sprite px -> plane px) is drawn tilted with the homography camera o M o ground^-1,
exact for everything on the table plane (the fingertip on the pin, the forearm's footprint) and close
for the raised parts. The azimuth nearest to the camera's heading relative to the hand is used,
with hysteresis (VIEW_HYSTERESIS_DEG); a change cross-fades over VIEW_CROSSFADE_S. (A permanent blend of
the two nearest azimuths, 30 degrees apart, shows two sets of fingers.)

Raised parts (the wrist ~8 cm, the shoulder ~15 cm above the fingertip) would land wrong through the
table homography, differently for the two azimuths (a double arm). So each azimuth also gets a small
screen-space affine, shared by its hand and arm layers (which agree on the table plane, so they stay
together), that moves the anchors (fingertip, thread exit, wrist, elbow, shoulder) to their true
perspective projection, from their heights (`lift`) measured in Blender; the fingertip stays exactly
on the pin (heights are taken relative to it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from stringart.render.camera import HIRES_MIN_ZOOM
from stringart.render.hand import (
    HandAssetError,
    HandPlacement,
    HandSpriteSet,
    ShadowSpec,
    _over_into,
    _shadow_into,
    _under_into,
    to_premultiplied,
)
from stringart.render.view import TiltView, apply_h, to3

if TYPE_CHECKING:
    from stringart.render.hand import HandRig

TILT_MATCH_DEG = 10.0  # a tilted set serves scenes tilted within this many degrees of its own tilt
VIEW_HYSTERESIS_DEG = 2.0  # another azimuth is taken once it is this much nearer than the current one
VIEW_CROSSFADE_S = 0.15
ARM_KEY = "arm:"


@dataclass(frozen=True)
class TiltViewSet:
    """One azimuth of a tilted set: the sprites and their ground affines (3x3, top-down raw px ->
    tilted raw px; keys: pose names and `arm:<level>`)."""

    azimuth_deg: float
    sprites: HandSpriteSet
    ground: dict[str, np.ndarray]
    lift: dict[str, dict[str, float]]  # same keys: anchor heights above the table, top-down px

    def mirrored(self, top: HandSpriteSet) -> TiltViewSet:
        """Left hand: both the top-down and the tilted sprites are flipped (x -> w - 1 - x)."""

        def flip(w: int) -> np.ndarray:
            return np.array([[-1.0, 0.0, w - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

        ground = {}
        for key, g in self.ground.items():
            if key.startswith(ARM_KEY):
                name = key[len(ARM_KEY) :]
                w_top, w_t = top.arms[name].image.shape[1], self.sprites.arms[name].image.shape[1]
            else:
                w_top, w_t = top.poses[key].image.shape[1], self.sprites.poses[key].image.shape[1]
            ground[key] = flip(w_t) @ g @ flip(w_top)
        return TiltViewSet(-self.azimuth_deg, self.sprites.left(), ground, self.lift)


class TiltHandSet:
    """All azimuths of one tilted sprite set (right hand as rendered)."""

    def __init__(self, tilt_deg: float, views: list[TiltViewSet]) -> None:
        self.tilt_deg = tilt_deg
        self.views = views
        self._sides: dict[str, list[TiltViewSet]] = {"right": views}

    @classmethod
    def load(cls, directory: Path) -> TiltHandSet:
        """Load `<directory>/views.json` and every view's sprite set."""
        directory = Path(directory)
        path = directory / "views.json"
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            tilt = float(meta["tilt_deg"])
            entries = meta["views"]
        except (OSError, KeyError, ValueError) as e:
            raise HandAssetError(f"{path}: invalid tilted sprite set: {e}") from e
        views = []
        for v in entries:
            d = directory / v["dir"]
            sprites = HandSpriteSet.load(d)
            hj = json.loads((d / "hands.json").read_text(encoding="utf-8"))
            ground, lift = {}, {}
            items = [(n, m) for n, m in hj["poses"].items()]
            items += [(ARM_KEY + n, m) for n, m in hj.get("arms", {}).items()]
            for key, m in items:
                if m.get("ground") is None:
                    raise HandAssetError(f"{d}: {key} has no ground affine")
                ground[key] = to3(np.asarray(m["ground"], float))
                lift[key] = {k: float(x) for k, x in m.get("lift", {}).items()}
            views.append(TiltViewSet(float(v["azimuth_deg"]), sprites, ground, lift))
        if len(views) < 3:
            raise HandAssetError(f"{path}: a tilted set needs at least 3 azimuths")
        return cls(tilt, views)

    @staticmethod
    def find(model_dir: Path, tilt_deg: float) -> TiltHandSet:
        """The tilted set of `model_dir` nearest to `tilt_deg` (within TILT_MATCH_DEG), cached."""
        found = []
        for d in sorted(Path(model_dir).glob("tilt*")):
            if (d / "views.json").is_file():
                try:
                    t = float(json.loads((d / "views.json").read_text(encoding="utf-8"))["tilt_deg"])
                except (OSError, KeyError, ValueError):
                    continue
                found.append((abs(t - tilt_deg), t, d))
        if not found or min(found)[0] > TILT_MATCH_DEG:
            have = ", ".join(f"{t:g}" for _, t, _ in found) or "none"
            raise HandAssetError(
                f"no tilted hand sprites for view.tilt_deg = {tilt_deg:g} in {model_dir} (have: {have}; "
                f"render them with scripts/hands/blender_hand.py --tilt)"
            )
        return _load_cached(str(min(found)[2].resolve()))

    def side(self, side: str, top: HandSpriteSet) -> list[TiltViewSet]:
        """The views for the left / right hand (`top`: the right-hand top-down set)."""
        if side not in self._sides:
            self._sides[side] = [v.mirrored(top) for v in self.views]
        return self._sides[side]


@lru_cache(maxsize=4)
def _load_cached(directory: str) -> TiltHandSet:
    return TiltHandSet.load(Path(directory))


@dataclass(frozen=True)
class PreparedTilt:
    """A tilted pose / arm at a sprite level: premultiplied uint8 RGBA and the 3x3 affine level-0
    top-down prepared px -> these px (on the table plane)."""

    image: np.ndarray
    ground: np.ndarray
    anchors: dict[str, tuple[float, float]]  # in these px


HAND_ANCHORS = ("fingertip", "thread_exit", "wrist", "elbow")
ARM_ANCHORS = ("wrist", "elbow", "shoulder")


def _fit_pinned(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 affine taking src[0] exactly to dst[0], least squares for the rest (N >= 3 points)."""
    x, y = (src[1:] - src[0]).T, (dst[1:] - dst[0]).T
    lin = y @ x.T @ np.linalg.inv(x @ x.T)
    return np.hstack([lin, (dst[0] - lin @ src[0])[:, None]])


def _scale_matrix(kx: float, ky: float) -> np.ndarray:
    """raw px -> resized px for a resize by (kx, ky) (pixel centres)."""
    return np.array([[kx, 0.0, 0.5 * kx - 0.5], [0.0, ky, 0.5 * ky - 0.5], [0.0, 0.0, 1.0]])


def _corners(m: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """Corners of a w x h image through the 3x3 `m`; None when one lies behind the camera."""
    c = np.array([[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [0.0, h - 1.0, 1.0], [w - 1.0, h - 1.0, 1.0]])
    q = c @ m.T
    if (q[:, 2] <= 1e-9).any():
        return None
    return q[:, :2] / q[:, 2:3]


class TiltDrawer:
    """Draws a `HandRig`'s placements with the tilted sprite set (owned by the rig)."""

    def __init__(self, rig: HandRig, tset: TiltHandSet, view: TiltView) -> None:
        self.rig = rig
        self.tset = tset
        self.view = view
        self._prepared: dict[tuple[str, str, int, int], PreparedTilt] = {}
        self._styled: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        self._dirs: dict[tuple[str, str], np.ndarray] = {}
        self._state: dict[str, tuple[int, int | None, float]] = {}

    def reset(self) -> None:
        """Forget the azimuth state."""
        self._state = {}

    # ------------------------------------------------------------ sprites

    def views(self, side: str) -> list[TiltViewSet]:
        return self.tset.side(side, self.rig.sprites)

    def prepared(self, side: str, key: str, k: int, level: int = 0) -> PreparedTilt:
        """Pose `key` (or `arm:<level>`) of view k at sprite `level`, scaled like the top-down sprite
        (the tilted px per top-down px on the table, horizontally, is 1), cached."""
        ck = (side, key, k, level)
        p = self._prepared.get(ck)
        if p is not None:
            return p
        rig = self.rig
        v = self.views(side)[k]
        top = rig._set(side)
        if key.startswith(ARM_KEY):
            name = key[len(ARM_KEY) :]
            raw_top = top.arms[name].image
            prep_top = rig.arm_sprite(side, name, 0).image
            src = np.clip(np.rint(to_premultiplied(v.sprites.arms[name].image) * 255.0), 0, 255)
            src = src.astype(np.uint8)
            meta = v.sprites.arms[name]
            names = ARM_ANCHORS
        else:
            raw_top = top.poses[key].image
            prep_top = rig.sprite(side, key, 0).image
            meta = v.sprites.poses[key]
            names = HAND_ANCHORS
            sk = (side, k)
            if sk not in self._styled:
                self._styled[sk] = v.sprites.styled(rig.cfg.style)
            src = self._styled[sk][key]
        s_top = _scale_matrix(prep_top.shape[1] / raw_top.shape[1], prep_top.shape[0] / raw_top.shape[0])
        g = v.ground[key]
        ratio = float(np.linalg.svd(g[:2, :2], compute_uv=False)[0])  # tilted px per top-down raw px
        k_t = (prep_top.shape[1] / raw_top.shape[1]) / ratio * (rig.detail if level else 1.0)
        nw, nh = max(1, int(round(src.shape[1] * k_t))), max(1, int(round(src.shape[0] * k_t)))
        img = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA if k_t < 1 else cv2.INTER_LINEAR)
        img.setflags(write=False)
        s_t = _scale_matrix(nw / src.shape[1], nh / src.shape[0])
        anchors = {n: tuple(apply_h(s_t, [getattr(meta, n)])[0]) for n in names}
        p = PreparedTilt(img, s_t @ g @ np.linalg.inv(s_top), anchors)
        self._prepared[ck] = p
        return p

    # ------------------------------------------------------------ azimuth

    def _view_dirs(self, side: str, pose: str) -> np.ndarray:
        """Per view: angle (rad) of the top-down sprite direction that the tilted sprite shows pointing
        straight up (away from its camera)."""
        key = (side, pose)
        if key not in self._dirs:
            angs = []
            for v in self.views(side):
                d = np.linalg.solve(v.ground[pose][:2, :2], np.array([0.0, -1.0]))
                angs.append(np.arctan2(d[1], d[0]))
            self._dirs[key] = np.asarray(angs)
        return self._dirs[key]

    def offsets(self, placement: HandPlacement) -> np.ndarray:
        """Per view: angle (degrees, -180..180) between its camera heading and the scene camera's
        heading over the hand at `placement`."""
        vd = self.view.view_dir(placement.fingertip)
        d = np.linalg.solve(placement.matrix[:, :2], np.asarray(vd, float))
        a = float(np.arctan2(d[1], d[0]))
        diff = (self._view_dirs(placement.side, placement.pose) - a + np.pi) % (2 * np.pi) - np.pi
        return np.degrees(diff)

    def choose(self, placement: HandPlacement, t: float) -> tuple[int, int | None, float]:
        """(view, view fading out, blend) at time t: the nearest view, with hysteresis and cross-fade."""
        off = np.abs(self.offsets(placement))
        best = int(np.argmin(off))
        cur, prev, t0 = self._state.get(placement.side, (None, None, 0.0))
        if cur is None:
            cur, prev = best, None
        elif best != cur and off[best] + VIEW_HYSTERESIS_DEG < off[cur]:
            prev, cur, t0 = cur, best, t
        blend = 1.0 if prev is None else float(np.clip((t - t0) / VIEW_CROSSFADE_S, 0.0, 1.0))
        if blend >= 1.0:
            prev = None
        self._state[placement.side] = (cur, prev, t0)
        return cur, prev, blend

    def bins(self, placement: HandPlacement) -> list[tuple[int, float]]:
        """The views drawn for `placement` with their weights."""
        if placement.view is None:
            return [(int(np.argmin(np.abs(self.offsets(placement)))), 1.0)]
        cur, prev, blend = placement.view
        return [(cur, blend)] if prev is None else [(cur, blend), (prev, 1.0 - blend)]

    # ------------------------------------------------------------ drawing

    def _true_anchors(
        self, side: str, key: str, m: np.ndarray, top_anchors: dict[str, tuple[float, float]], base: float
    ) -> tuple[np.ndarray, float]:
        """Screen-before-camera (1x screen) positions of a layer's anchors at their true heights, given
        its top-down placement `m` (3x3 level-0 px -> plane); heights relative to `base` (plane px).
        Also returns the fingertip height (plane px) for hand layers."""
        rig = self.rig
        top = rig._set(side)
        if key.startswith(ARM_KEY):
            name = key[len(ARM_KEY) :]
            k_top = rig.arm_sprite(side, name, 0).image.shape[1] / top.arms[name].image.shape[1]
        else:
            k_top = rig.sprite(side, key, 0).image.shape[1] / top.poses[key].image.shape[1]
        s_m = float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
        lift = self.views(side)[0].lift[key]
        names = list(top_anchors)
        h = np.array([lift.get(n, 0.0) for n in names]) * k_top * s_m
        plane = apply_h(m, np.array([top_anchors[n] for n in names]))
        tip = float(h[0]) if names[0] == "fingertip" else base
        return self.view.project3(plane, h - (tip if names[0] == "fingertip" else base)), tip

    def matrices(
        self, placement: HandPlacement, camera: np.ndarray, level: int = 0
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[tuple[np.ndarray, np.ndarray, float]]]:
        """(hand items, arm items): (image, 3x3 image -> output, weight) for one placement."""
        p = placement
        cam = to3(camera)
        screen = cam @ np.linalg.inv(self.view.H)  # the camera's 2D move (affine)
        m_hand = to3(p.matrix)
        spr0 = self.rig.sprite(p.side, p.pose, 0)
        hand_true, tip = self._true_anchors(
            p.side, p.pose, m_hand, {n: getattr(spr0, n) for n in HAND_ANCHORS}, 0.0
        )
        hand_true = apply_h(screen, hand_true)
        arm_true = {}
        for name in (p.arm, p.arm_from):
            if name is not None and name not in arm_true:
                a0 = self.rig.arm_sprite(p.side, name, 0)
                m_arm = to3(self.rig.arm_world(p, name))
                pts, _ = self._true_anchors(
                    p.side, ARM_KEY + name, m_arm, {n: getattr(a0, n) for n in ARM_ANCHORS}, tip
                )
                arm_true[name] = (m_arm, apply_h(screen, pts))
        hands, arms = [], []
        for k, wk in self.bins(p):
            spr = self.prepared(p.side, p.pose, k, level)
            hg = cam @ m_hand @ np.linalg.inv(spr.ground)
            src = [apply_h(hg, np.array([spr.anchors[n] for n in HAND_ANCHORS]))]
            dst = [hand_true]
            warps = {}
            for name in (p.arm, p.arm_from):
                if name is None or name in warps:
                    continue
                arm = self.prepared(p.side, ARM_KEY + name, k, level)
                m_arm, true = arm_true[name]
                warps[name] = (arm, cam @ m_arm @ np.linalg.inv(arm.ground))
                if name == p.arm:  # the shoulder of the main reach level joins the fit
                    i = ARM_ANCHORS.index("shoulder")
                    src.append(apply_h(warps[name][1], [arm.anchors["shoulder"]]))
                    dst.append(true[i : i + 1])
            fix = to3(_fit_pinned(np.vstack(src), np.vstack(dst)))
            hands.append((spr.image, fix @ hg, wk))
            for name, wa in ((p.arm, p.arm_blend), (p.arm_from, 1.0 - p.arm_blend)):
                if name is None or wa <= 1e-4:
                    continue
                arm, ha = warps[name]
                arms.append((arm.image, fix @ ha, wk * wa))
        return hands, arms

    def draw(
        self,
        frame: np.ndarray,
        layers: list[tuple[HandPlacement, float]],
        opacity: float,
        camera: np.ndarray | None,
        zoom: float,
        shadow: ShadowSpec | None,
    ) -> None:
        """Like `HandRig.draw`, with the tilted sprites (`camera`: 3x3 plane -> output, None = H)."""
        cam = self.view.H if camera is None else to3(camera)
        level = 1 if (self.rig.detail > 1.0 and zoom >= HIRES_MIN_ZOOM) else 0
        hand_items, arm_items = [], []
        for p, w in layers:
            hs, ar = self.matrices(p, cam, level)
            hand_items += [(img, m, w * wk) for img, m, wk in hs]
            arm_items += [(img, m, w * wa) for img, m, wa in ar]
        fh, fw = frame.shape[:2]
        pts = []
        for img, m, _ in hand_items:
            c = _corners(m, img.shape[1], img.shape[0])
            if c is not None:
                pts.append(c)
        for img, m, _ in arm_items:  # the arm continues past its bottom edge (BORDER_REPLICATE)
            h, w = img.shape[:2]
            c = _corners(m, w, h)
            if c is None:
                continue
            down = apply_h(m, [((w - 1) / 2.0, h)])[0] - apply_h(m, [((w - 1) / 2.0, h - 1.0)])[0]
            down = down / max(float(np.hypot(*down)), 1e-12) * float(np.hypot(fw, fh))
            pts += [c, c[2:] + down]
        if not pts:
            return
        allp = np.vstack(pts)
        x0, y0 = (int(v) - 1 for v in np.floor(allp.min(axis=0)))
        x1, y1 = (int(v) + 2 for v in np.ceil(allp.max(axis=0)))
        if shadow is not None:
            pad = int(np.ceil(np.hypot(*shadow.offset) + 3 * shadow.sigma)) + 2
            x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
        if x0 >= x1 or y0 >= y1:
            return
        roi = (x0, y0, x1, y1)
        acc = warp_mean(hand_items, roi)
        if acc is None:
            return
        arm_acc = warp_mean(arm_items, roi, cv2.BORDER_REPLICATE)
        if arm_acc is not None:
            _under_into(acc, arm_acc)
        out = frame[y0:y1, x0:x1]
        if shadow is not None and shadow.opacity > 0:
            _shadow_into(out, self.rig._shadow_mask(acc[..., 3], shadow), float(min(shadow.opacity, 1.0)))
        _over_into(out, acc, float(min(opacity, 1.0)))

    def fingertip_screen(self, placement: HandPlacement, camera: np.ndarray | None = None) -> np.ndarray:
        """Where the placement's fingertip lands on screen (the table-plane projection)."""
        cam = self.view.H if camera is None else to3(camera)
        return apply_h(cam, np.asarray([placement.fingertip], float))[0]


def warp_mean(
    items: list[tuple[np.ndarray, np.ndarray, float]],
    roi: tuple[int, int, int, int],
    border: int = cv2.BORDER_CONSTANT,
) -> np.ndarray | None:
    """Weighted mean of premultiplied images warped into `roi` by their 3x3 output homographies."""
    x0, y0, x1, y1 = roi
    shift = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
    acc: np.ndarray | None = None
    total = 0.0
    for img, m, w in items:
        if w <= 1e-4:
            continue
        warped = cv2.warpPerspective(
            img, shift @ m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=border
        )
        if acc is None:
            acc, total = warped, w
        else:
            acc = cv2.addWeighted(acc, total / (total + w), warped, w / (total + w), 0.0)
            total += w
    return acc
