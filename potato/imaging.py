"""GPU-side colormapping and a dependency-free PNG encoder.

Colormaps are evaluated on the device so only the final (downscaled) uint8 frame
crosses the PCIe bus, which keeps the CPU out of the hot path.
"""

import base64
import struct
import zlib

import numpy as np
import torch
import torch.nn.functional as F

# Polynomial fits of the matplotlib colormaps (coefficients c0..c6 per channel).
_POLY = {
    "viridis": [
        (0.2777273272234177, 0.005407344544966578, 0.3340998053353061),
        (0.1050930431085774, 1.404613529898575, 1.384590162594685),
        (-0.3308618287255563, 0.214847559468213, 0.09509516302823659),
        (-4.634230498983486, -5.799100973351585, -19.33244095627987),
        (6.228269936347081, 14.17993336680509, 56.69055260068105),
        (4.776384997670288, -13.74514537774601, -65.35303263337234),
        (-5.435455855934631, 4.645852612178535, 26.3124352495832),
    ],
    "plasma": [
        (0.05873234392399702, 0.02333670892565664, 0.5433401826748754),
        (2.176514634195958, 0.2383834171260182, 0.7539604599784036),
        (-2.689460476458034, -7.455851135738909, 3.110799939717086),
        (6.130348345893603, 42.3461881477227, -28.51885465332158),
        (-11.10743619062271, -82.66631109428045, 60.13984767418263),
        (10.02306557647065, 71.41361770095349, -54.07218655560067),
        (-3.658713842777788, -22.93153465461149, 18.19190778539828),
    ],
    "magma": [
        (-0.002136485053939582, -0.000749655052795221, -0.005386127855323933),
        (0.2516605407371642, 0.6775232436837668, 2.494026599312351),
        (8.353717279216625, -3.577719514958484, 0.3144679030132573),
        (-27.66873308576866, 14.26473078096533, -13.64921318813922),
        (52.17613981234068, -27.94360607168351, 12.94416944238394),
        (-50.76852536473588, 29.04658282127291, 4.23415299384598),
        (18.65570506591883, -11.48977351997711, -5.601961508734096),
    ],
    "inferno": [
        (0.0002189403691192265, 0.001651004631001012, -0.01948089843709184),
        (0.1065134194856116, 0.5639564367884091, 3.932712388889277),
        (11.60249308247187, -3.972853965665698, -15.9423941062914),
        (-41.70399613139459, 17.43639888205313, 44.35414519872813),
        (77.162935699427, -33.40235894210092, -81.80730925738993),
        (-71.31942824499214, 32.62606426397723, 73.20951985803202),
        (25.13112622477341, -12.24266895238567, -23.07032500287172),
    ],
    "turbo": [
        (0.13572138, 0.09140261, 0.10667330),
        (4.61539260, 2.19418839, 12.64194608),
        (-42.66032258, 4.84296658, -60.58204836),
        (132.13108234, -14.18503333, 110.36276771),
        (-152.94239396, 4.27729857, -89.90310912),
        (59.28637943, 2.82956604, 27.34824973),
        (0.0, 0.0, 0.0),
    ],
}

# Cosine palettes (a + b*cos(2*pi*(c*t + d))); cyclic, great for fractal banding.
_COSINE = {
    "cosmic": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), (0.0, 0.1, 0.2)),
    "ember": ((0.5, 0.3, 0.2), (0.5, 0.3, 0.2), (1.0, 1.0, 0.5), (0.0, 0.1, 0.2)),
    "ocean": ((0.2, 0.5, 0.6), (0.2, 0.4, 0.4), (1.0, 1.0, 1.0), (0.3, 0.2, 0.2)),
}

COLORMAPS = list(_POLY) + list(_COSINE) + ["gray"]

_lut_cache = {}


def _build_lut(name):
    t = np.linspace(0.0, 1.0, 256)[:, None]
    if name in _POLY:
        coeffs = np.array(_POLY[name])
        rgb = sum(coeffs[i] * t**i for i in range(len(coeffs)))
    elif name in _COSINE:
        a, b, c, d = (np.array(v) for v in _COSINE[name])
        rgb = a + b * np.cos(2 * np.pi * (c * t + d))
    else:
        rgb = np.repeat(t, 3, axis=1)
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def colormap_lut(name, device):
    key = (name if name in COLORMAPS else "magma", str(device))
    if key not in _lut_cache:
        _lut_cache[key] = torch.from_numpy(_build_lut(key[0])).to(device)
    return _lut_cache[key]


def _downscale(t, max_side):
    """Area-downscale an HxW or HxWxC tensor so its longest side fits max_side."""
    h, w = t.shape[0], t.shape[1]
    if max_side is None or max(h, w) <= max_side:
        return t
    scale = max_side / max(h, w)
    size = (max(1, int(h * scale)), max(1, int(w * scale)))
    x = t.float()
    x = x[None, None] if x.ndim == 2 else x.permute(2, 0, 1)[None]
    x = F.interpolate(x, size=size, mode="area")[0]
    return x[0] if t.ndim == 2 else x.permute(1, 2, 0)


def to_rgb(data, cmap="magma", vmin=None, vmax=None, max_side=None):
    """Convert a scalar field or RGB array (tensor or ndarray) to an HxWx3 uint8 numpy frame."""
    t = data if isinstance(data, torch.Tensor) else torch.as_tensor(np.asarray(data))
    t = t.detach()
    if t.ndim == 3 and t.shape[-1] in (3, 4):
        t = t[..., :3]
        if t.dtype == torch.uint8:
            t = t.float() / 255.0
        t = _downscale(t.float(), max_side)
        return (t.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
    if t.ndim != 2:
        raise ValueError(f"image data must be HxW or HxWx3, got shape {tuple(t.shape)}")
    t = _downscale(t.float(), max_side)
    lo = t.min() if vmin is None else torch.tensor(float(vmin), device=t.device)
    hi = t.max() if vmax is None else torch.tensor(float(vmax), device=t.device)
    norm = ((t - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1)
    idx = (norm * 255).long()
    return colormap_lut(cmap, t.device)[idx].cpu().numpy()


def encode_png(rgb):
    """Encode an HxWx3 uint8 array as PNG bytes using only zlib."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    raw = np.empty((h, 1 + w * 3), dtype=np.uint8)
    raw[:, 0] = 0  # filter type: none
    raw[:, 1:] = rgb.reshape(h, w * 3)

    def chunk(tag, payload):
        body = tag + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"".join([
        b"\x89PNG\r\n\x1a\n",
        chunk(b"IHDR", header),
        chunk(b"IDAT", zlib.compress(raw.tobytes(), 3)),
        chunk(b"IEND", b""),
    ])


def png_data_url(rgb):
    return "data:image/png;base64," + base64.b64encode(encode_png(rgb)).decode("ascii")
