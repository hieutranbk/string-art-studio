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

Runtime relighting (task 5.8) is a *delta* on the styled beauty sprite: only the light-dependent
terms are re-evaluated,

    colour_c(l) = beauty_c + k_sun_c (sun(l) - sun(l0)) + k_half_c (half(l)^p - half(l0)^p)

with k_sun = albedo (D3 + D4 ao) + spec S6 and k_half = spec (S4 + S5 ao). At the original light l0
this returns the beauty exactly (also for metals, whose fit is rough), nail polish is painted on the
albedo first so the polish gets the new light, and accessories carry their own coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit, prange

from stringart.generator.darkness import linear_to_srgb, srgb_to_linear

NORMAL_BLUR_PX = 2.0
_SRGB8_LINEAR = srgb_to_linear(np.arange(256, dtype=np.float64) / 255.0).astype(np.float32)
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
        return _SRGB8_LINEAR[self.albedo[..., :3]]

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


# ---------------------------------------------------------------------------- runtime (task 5.8)

SRGB_LUT_SIZE = 16384
_SRGB_LUT = (linear_to_srgb(np.linspace(0.0, 1.0, SRGB_LUT_SIZE)) * 255.0).astype(np.float32)


@dataclass
class RelightLayer:
    """Straight per-pixel light coefficients in one sprite grid (see module docstring)."""

    k_sun: np.ndarray  # (h, w, 3) float32
    k_half: np.ndarray  # (h, w, 3)
    normal: np.ndarray  # (h, w, 3) unit
    shininess: np.ndarray  # (h, w)
    alpha: np.ndarray  # (h, w) float32 0..1, coverage (weights for resampling)


def light_coefficients(maps: RelightMaps, model: ShadingModel) -> tuple[np.ndarray, np.ndarray]:
    """(k_sun, k_half), (h, w, 3) float32 each, from the albedo / specular / AO maps."""
    ao = maps.ao()[..., None]
    d = model.diffuse.astype(np.float32)
    sp = model.specular.astype(np.float32)
    albedo, spec = maps.albedo_linear(), maps.specular_linear()
    k_sun = albedo * (d[:, 3] + d[:, 4] * ao) + spec * sp[:, 6]
    k_half = spec * (sp[:, 4] + sp[:, 5] * ao)
    return k_sun.astype(np.float32), k_half.astype(np.float32)


def light_terms(n: np.ndarray, shininess: np.ndarray, light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sun(l) = max(n.l, 0) and half(l)^p per pixel."""
    light = unit(light)
    half = unit(light + np.array([0.0, 0.0, 1.0]))
    sun = np.maximum(n @ light.astype(np.float32), 0.0)
    h = np.maximum(n @ half.astype(np.float32), 0.0)
    return sun, np.where(h > 0, h ** np.maximum(shininess, 1e-3), 0.0).astype(np.float32)


def resize_layer(layer: RelightLayer, size: tuple[int, int]) -> RelightLayer:
    """Resample to `size` (w, h): alpha-weighted (premultiplied) area / linear filtering."""
    h0 = layer.alpha.shape[0]
    interp = cv2.INTER_AREA if size[1] < h0 else cv2.INTER_LINEAR
    a = layer.alpha
    ra = cv2.resize(a, size, interpolation=interp)
    inv = np.where(ra > 1e-4, 1.0 / np.maximum(ra, 1e-4), 0.0)

    def rs(x: np.ndarray) -> np.ndarray:
        w = a[..., None] if x.ndim == 3 else a
        r = cv2.resize(np.ascontiguousarray(x * w), size, interpolation=interp)
        return r * (inv[..., None] if x.ndim == 3 else inv)

    n = rs(layer.normal)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    return RelightLayer(
        rs(layer.k_sun).astype(np.float32),
        rs(layer.k_half).astype(np.float32),
        n.astype(np.float32),
        rs(layer.shininess).astype(np.float32),
        ra,
    )


@dataclass
class PackedRelight:
    """`RelightLayer` restricted to its visible pixels (flat index), ready for the kernel."""

    shape: tuple[int, int]
    idx: np.ndarray  # (m,) int64 flat pixel index
    rest: np.ndarray  # (m, 3) float32
    k_sun: np.ndarray
    k_half: np.ndarray
    normal: np.ndarray
    shininess: np.ndarray  # (m,)
    alpha: np.ndarray  # (m,) uint8

    @classmethod
    def build(
        cls, layer: RelightLayer, styled: np.ndarray, light0: tuple[float, float, float]
    ) -> PackedRelight:
        """Pack `layer` (same grid as `styled`) on the visible pixels of `styled` (premultiplied uint8
        RGBA, the colour at the original light `light0`); the rest term makes colour(light0) = styled."""
        on = styled[..., 3] > 0
        idx = np.flatnonzero(on).astype(np.int64)
        alpha = np.ascontiguousarray(styled[..., 3][on])
        a = alpha.astype(np.float32)[:, None] / 255.0
        straight = np.clip(styled[..., :3][on].astype(np.float32) / 255.0 / a, 0.0, 1.0)
        colour = srgb_to_linear(straight).astype(np.float32)
        k_sun = np.ascontiguousarray(layer.k_sun[on], np.float32)
        k_half = np.ascontiguousarray(layer.k_half[on], np.float32)
        normal = np.ascontiguousarray(layer.normal[on], np.float32)
        shin = np.ascontiguousarray(layer.shininess[on], np.float32)
        sun0, half0 = light_terms(normal, shin, np.asarray(light0))
        rest = (colour - k_sun * sun0[:, None] - k_half * half0[:, None]).astype(np.float32)
        return cls((int(on.shape[0]), int(on.shape[1])), idx, rest, k_sun, k_half, normal, shin, alpha)

    def render(self, light: tuple[float, float, float] | np.ndarray) -> np.ndarray:
        """Premultiplied uint8 RGBA sprite lit from `light` (sprite space, towards the light)."""
        out = np.zeros((*self.shape, 4), np.uint8)
        lt = unit(light)
        half = unit(lt + np.array([0.0, 0.0, 1.0]))
        _relight_kernel(
            out,
            self.idx,
            self.rest,
            self.k_sun,
            self.k_half,
            self.normal,
            self.shininess,
            self.alpha,
            lt.astype(np.float32),
            half.astype(np.float32),
            _SRGB_LUT,
        )
        return out


@njit(cache=True, parallel=True)
def _relight_kernel(out, idx, rest, k_sun, k_half, normal, shin, alpha, light, half, lut):  # noqa: ANN001
    w = out.shape[1]
    top = lut.size - 1
    for i in prange(idx.size):
        p = idx[i]
        y = p // w
        x = p - y * w
        n0, n1, n2 = normal[i, 0], normal[i, 1], normal[i, 2]
        s = n0 * light[0] + n1 * light[1] + n2 * light[2]
        if s < 0.0:
            s = 0.0
        hh = n0 * half[0] + n1 * half[1] + n2 * half[2]
        hp = np.exp(shin[i] * np.log(hh)) if hh > 1e-6 else 0.0
        a = alpha[i] / 255.0
        for c in range(3):
            v = rest[i, c] + k_sun[i, c] * s + k_half[i, c] * hp
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            out[y, x, c] = np.uint8(lut[int(v * top + 0.5)] * a + 0.5)
        out[y, x, 3] = alpha[i]
