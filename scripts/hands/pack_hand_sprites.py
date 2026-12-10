"""Pack raw Blender hand renders into the runtime sprite set (docs/04 §5.2).

    python scripts/hands/pack_hand_sprites.py <raw_dir> assets/hands/young_female

Input: the files written by `blender_hand.py` (<pose>.beauty/.nails/.nailtip/.acc_*.png + raw.json).
Output (all PNG straight alpha, sRGB):
  <pose>.png               hand + arm, cut across the upper arm at the bottom edge
  <pose>.nails.png         R = polish shading (white gloss render), G = French-tip mask,
                           B = finger id (51 * (1..5), thumb..little finger), A = nail coverage
  <pose>.<accessory>.png   accessory layer, cropped; `offset` in hands.json places it on the hand
  hands.json               anchors in sprite pixels (see `stringart.render.hand.HandPose`)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PAD = 4


def _load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def _bbox(alpha: np.ndarray, thr: int = 0) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(alpha > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def pack_pose(raw: Path, out: Path, name: str, m: dict, accessories: list[str]) -> dict:
    beauty = _load(raw / f"{name}.beauty.png")
    cut = int(math.floor(m["upper_arm_cut"][1]))
    beauty = beauty[:cut]
    x0, y0, x1, _ = _bbox(beauty[..., 3])
    x0, y0, x1 = max(x0 - PAD, 0), max(y0 - PAD, 0), min(x1 + PAD, beauty.shape[1])
    hand = beauty[y0:, x0:x1].copy()
    last = hand[-1, :, 3]
    cols = np.nonzero(last > 128)[0]
    if len(cols) < 10 or (np.diff(cols) > 1).any():
        raise ValueError(f"{name}: the cut row is not a single arm cross-section")
    Image.fromarray(hand).save(out / f"{name}.png", optimize=True)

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
        img = _load(raw / f"{name}.acc_{acc}.png")[:cut, x0:x1][y0:]
        b = _bbox(img[..., 3])
        if b is None:
            continue
        ax0, ay0, ax1, ay1 = b
        Image.fromarray(img[ay0:ay1, ax0:ax1]).save(out / f"{name}.{acc}.png", optimize=True)
        acc_info[acc] = {"file": f"{name}.{acc}.png", "offset": [ax0, ay0]}

    h, w = hand.shape[:2]
    exit_pt = [round(float(cols.mean()), 2), float(h - 1)]
    tipp = shift(m["fingertip"])
    ik, pk = shift(m["index_knuckle"]), shift(m["pinky_knuckle"])
    return {
        "file": f"{name}.png",
        "size": [w, h],
        "fingertip": tipp,
        "thread_exit": shift(m["thread_exit"]),
        "wrist": shift(m["wrist"]),
        "arm_exit": exit_pt,
        "arm_exit_width": int(len(cols)),
        "arm_direction_deg": round(math.degrees(math.atan2(exit_pt[1] - tipp[1], exit_pt[0] - tipp[0])), 2),
        "hand_width_px": round(1.35 * math.dist(ik, pk), 2),
        "nails": nail_info,
        "accessories": acc_info,
    }


def main() -> None:
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((raw / "raw.json").read_text())
    accessories = sorted({p.name.split(".acc_")[1][:-4] for p in raw.glob("*.acc_*.png")})
    poses = {name: pack_pose(raw, out, name, m, accessories) for name, m in meta["poses"].items()}
    info = {
        "name": out.name,
        "hand": "right",
        "source": "MakeHuman / MPFB2 (CC0), rendered by scripts/hands/blender_hand.py",
        "license": "CC0-1.0",
        "light_from": "upper-left",
        "accessories": accessories,
        "poses": poses,
    }
    (out / "hands.json").write_bytes((json.dumps(info, indent=1) + "\n").encode("utf-8"))
    total = sum(p.stat().st_size for p in out.glob("*.png"))
    print(f"{len(poses)} poses, {len(list(out.glob('*.png')))} png, {total / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
