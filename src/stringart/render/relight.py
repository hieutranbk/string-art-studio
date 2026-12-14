"""Relightable hand sprite layers (docs/09 §B.2, task 5.7; runtime relighting is task 5.8).

Every hand pose (and accessory layer) of a v2 sprite set carries three extra 8-bit RGBA maps, all
in the pixel grid of the layer they belong to:

- `albedo`:  RGB = diffuse colour (sRGB encoded), A = coverage (same as the beauty sprite);
- `normal`:  RGB = surface normal * 0.5 + 0.5 in sprite space (x right, y down, z towards the
  camera), slightly blurred (`NORMAL_BLUR_PX`) because skin subsurface scattering softens the
  light; A = height above the lowest point of the pose, in `height_scale` pixels per code;
- `surface`: RGB = sqrt(specular colour) (linear Blender glossy colour), A = ambient occlusion.

Shading (linear light, per colour channel c, coefficients fitted by the packer per material):

    colour_c = albedo_c * (D_c . diffuse_basis) + spec_c * (S_c . specular_basis)

with `diffuse_basis = [ao, ao nz, ao nz^2, sun, ao sun]`, `specular_basis = [ao, ao nz, ao nz^2,
ao env, half^p, ao half^p, sun]`, `sun = max(n.l, 0)`, `half = max(n.h, 0)` for the light direction
l (towards the light) and the orthographic view v = +z; `env` is the studio environment ramp seen in
the mirror direction (`ENV_RAMP`, what metals reflect). The ambient terms only depend on nz, so they
do not change when the sprite turns about the camera axis; only `l` does (task 5.8).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stringart.generator.darkness import linear_to_srgb, srgb_to_linear

NORMAL_BLUR_PX = 2.0
DIFFUSE_TERMS = ("ao", "ao_nz", "ao_nz2", "sun", "ao_sun")
SPECULAR_TERMS = ("ao", "ao_nz", "ao_nz2", "ao_env", "half", "ao_half", "sun")
SHININESS_CANDIDATES = (8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 128.0)
# studio environment of blender_hand.py: a ramp on the reflected ray's z, r_z = 2 nz^2 - 1 for the
# orthographic view; the colour ramp runs over (r_z + 1) / 2 = nz^2 from ENV_RAMP[0] to ENV_RAMP[1]
ENV_RAMP = (0.35, 0.75)


@dataclass(frozen=True)
class ShadingModel:
    """Fitted coefficients of one material (hand skin or one accessory)."""

    shininess: float
    diffuse: np.ndarray  # (3, len(DIFFUSE_TERMS)) float64, per RGB channel
    specular: np.ndarray  # (3, len(SPECULAR_TERMS))
    fit_error: float = 0.0  # mean |sRGB error| * 255 on the training pixels

    def to_json(self) -> dict:
        """JSON-friendly dict (hands.json `shading`)."""
        return {
            "shininess": self.shininess,
            "diffuse": np.round(self.diffuse, 5).tolist(),
            "specular": np.round(self.specular, 5).tolist(),
            "fit_error": round(self.fit_error, 3),
        }


@dataclass
class RelightMaps:
    """The three relighting maps of one layer (uint8 RGBA each, same size)."""

    albedo: np.ndarray
    normal: np.ndarray
    surface: np.ndarray
    height_scale: float

    def mirrored(self) -> RelightMaps:
        """Left hand: flip horizontally; the normal's x component changes sign."""
        normal = self.normal[:, ::-1].copy()
        normal[..., 0] = 255 - normal[..., 0]
        return RelightMaps(
            self.albedo[:, ::-1].copy(), normal, self.surface[:, ::-1].copy(), self.height_scale
        )

    def albedo_linear(self) -> np.ndarray:
        """(h, w, 3) float32 linear albedo."""
        return srgb_to_linear(self.albedo[..., :3].astype(np.float32) / 255.0).astype(np.float32)

    def specular_linear(self) -> np.ndarray:
        """(h, w, 3) float32 linear specular colour."""
        return (self.surface[..., :3].astype(np.float32) / 255.0) ** 2

    def ao(self) -> np.ndarray:
        """(h, w) float32 ambient occlusion."""
        return self.surface[..., 3].astype(np.float32) / 255.0

    def normals(self) -> np.ndarray:
        """(h, w, 3) float32 unit normals in sprite space."""
        return decode_normals(self.normal)

    def height_px(self) -> np.ndarray:
        """(h, w) float32 height above the lowest point of the pose, in sprite pixels."""
        return self.normal[..., 3].astype(np.float32) * self.height_scale


def encode_normals(n: np.ndarray) -> np.ndarray:
    """(h, w, 3) unit normals -> uint8 RGB."""
    return np.clip(np.rint((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def decode_normals(arr: np.ndarray) -> np.ndarray:
    """uint8 RGB(A) -> (h, w, 3) float32 unit normals (zero-length maps to +z)."""
    n = arr[..., :3].astype(np.float32) / 127.5 - 1.0
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    up = np.zeros_like(n)
    up[..., 2] = 1.0
    return np.where(length > 1e-3, n / np.maximum(length, 1e-6), up)


def unit(v: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Normalised float64 3-vector."""
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


def diffuse_basis(n: np.ndarray, ao: np.ndarray, light: np.ndarray) -> np.ndarray:
    """(..., 5) diffuse basis (see module docstring)."""
    nz = n[..., 2]
    sun = np.maximum(n @ light.astype(np.float32), 0.0)
    return np.stack([ao, ao * nz, ao * nz * nz, sun, ao * sun], axis=-1)


def specular_basis(n: np.ndarray, ao: np.ndarray, light: np.ndarray, shininess: float) -> np.ndarray:
    """(..., 6) specular basis (see module docstring)."""
    nz = n[..., 2]
    half = unit(light + np.array([0.0, 0.0, 1.0])).astype(np.float32)
    h = np.maximum(n @ half, 0.0) ** np.float32(shininess)
    sun = np.maximum(n @ light.astype(np.float32), 0.0)
    env = np.clip((nz * nz - ENV_RAMP[0]) / (ENV_RAMP[1] - ENV_RAMP[0]), 0.0, 1.0)
    return np.stack([ao, ao * nz, ao * nz * nz, ao * env, h, ao * h, sun], axis=-1)


def shade_linear(
    albedo: np.ndarray,
    spec: np.ndarray,
    n: np.ndarray,
    ao: np.ndarray,
    model: ShadingModel,
    light: np.ndarray,
) -> np.ndarray:
    """Linear RGB of the shading model for decoded maps (any leading shape)."""
    bd = diffuse_basis(n, ao, light)
    bs = specular_basis(n, ao, light, model.shininess)
    d = bd @ model.diffuse.T.astype(np.float32)
    s = bs @ model.specular.T.astype(np.float32)
    return albedo * d + spec * s


def shade(maps: RelightMaps, model: ShadingModel, light_dir: tuple[float, float, float]) -> np.ndarray:
    """Relit straight-alpha uint8 RGBA of a layer for `light_dir` (sprite space, towards the light)."""
    lin = shade_linear(
        maps.albedo_linear(), maps.specular_linear(), maps.normals(), maps.ao(), model, unit(light_dir)
    )
    rgb = np.clip(np.rint(linear_to_srgb(np.clip(lin, 0.0, 1.0)) * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([rgb, maps.albedo[..., 3]])


def fit_shading(
    albedo: np.ndarray,
    spec: np.ndarray,
    n: np.ndarray,
    ao: np.ndarray,
    target: np.ndarray,
    light: np.ndarray,
    shininess: tuple[float, ...] = SHININESS_CANDIDATES,
) -> ShadingModel:
    """Least-squares fit of the coefficients on sample pixels (all arrays (N, k), linear light).

    The model is linear in its coefficients for a fixed shininess, so each candidate shininess is one
    least-squares solve per channel; the one with the lowest mean sRGB error wins."""
    light = unit(light)
    bd = diffuse_basis(n, ao, light).astype(np.float64)
    ref = linear_to_srgb(np.clip(target, 0.0, 1.0))
    best: ShadingModel | None = None
    for p in shininess:
        bs = specular_basis(n, ao, light, p).astype(np.float64)
        dc, sc = [], []
        for c in range(3):
            x = np.hstack([albedo[:, c : c + 1] * bd, spec[:, c : c + 1] * bs])
            coef = np.linalg.lstsq(x, target[:, c].astype(np.float64), rcond=None)[0]
            dc.append(coef[: bd.shape[1]])
            sc.append(coef[bd.shape[1] :])
        model = ShadingModel(float(p), np.array(dc), np.array(sc))
        pred = shade_linear(albedo, spec, n, ao, model, light)
        err = float(np.abs(linear_to_srgb(np.clip(pred, 0.0, 1.0)) - ref).mean() * 255.0)
        if best is None or err < best.fit_error:
            best = ShadingModel(model.shininess, model.diffuse, model.specular, err)
    assert best is not None
    return best


def shading_from_json(d: dict) -> ShadingModel:
    """Inverse of `ShadingModel.to_json`."""
    return ShadingModel(
        float(d["shininess"]),
        np.asarray(d["diffuse"], dtype=np.float64),
        np.asarray(d["specular"], dtype=np.float64),
        float(d.get("fit_error", 0.0)),
    )
