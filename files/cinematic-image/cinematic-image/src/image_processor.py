"""
Image -> voxel relief conversion.

Loads any PNG/JPG/JPEG, handles transparency, resamples it onto a voxel grid
whose resolution is chosen so the final structure contains roughly
`cfg.num_particles` cubes, derives a depth (relief) map and builds the voxel
list: front surface + solid side walls + optional dimmed back plate.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class VoxelData:
    positions: np.ndarray      # (N,3) float32, world units, centred on the origin
    colors: np.ndarray         # (N,3) float32, LINEAR rgb
    kind: np.ndarray           # (N,) uint8: 0 front, 1 side wall, 2 back plate
    pitch: float               # world size of one grid cell
    grid: tuple                # (cols, rows, layers)
    half_extent: np.ndarray    # (3,) half size of the bounding box

    @property
    def count(self) -> int:
        return len(self.positions)


# --------------------------------------------------------------------- loading
def load_image(path: str, max_side: int):
    """Return (rgb float32 HxWx3 in 0..1, alpha float32 HxW in 0..1)."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGBA")          # palette / LA / CMYK -> RGBA
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr[..., :3].copy(), arr[..., 3].copy()


def _resample(rgb, alpha, cols, rows):
    """Alpha-aware resize (premultiplied) to avoid dark/white fringes."""
    h, w = alpha.shape
    interp = cv2.INTER_AREA if (cols < w or rows < h) else cv2.INTER_CUBIC
    pre = rgb * alpha[..., None]
    pre_r = cv2.resize(pre, (cols, rows), interpolation=interp)
    a_r = cv2.resize(alpha, (cols, rows), interpolation=interp)
    rgb_r = pre_r / np.maximum(a_r[..., None], 1e-4)
    return np.clip(rgb_r, 0, 1), np.clip(a_r, 0, 1)


def _luma(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


# ------------------------------------------------------------------ colour/mask
def _build_mask(rgb, alpha, cfg):
    mask = alpha >= cfg.alpha_threshold
    if cfg.drop_dark > 0:
        mask &= _luma(rgb) >= cfg.drop_dark
    if cfg.remove_bg > 0:
        u8 = np.ascontiguousarray((rgb * 255).astype(np.uint8))
        h, w = mask.shape
        flood = np.zeros((h + 2, w + 2), np.uint8)
        tol = (int(cfg.remove_bg),) * 3
        for seed in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if not flood[seed[1] + 1, seed[0] + 1]:
                cv2.floodFill(u8.copy(), flood, seed, (0, 0, 0), tol, tol,
                              4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        mask &= flood[1:-1, 1:-1] == 0
    return mask


def _apply_color_mode(rgb, cfg):
    lum = _luma(rgb)[..., None]
    if cfg.color_mode == "mono":
        out = np.array(cfg.tint, np.float32) * (0.25 + 0.95 * lum)
    elif cfg.color_mode == "duotone":
        t = np.clip(lum, 0, 1)
        out = (np.array(cfg.tint, np.float32) * (1 - t) +
               np.array(cfg.tint2, np.float32) * t) * (0.35 + 0.8 * lum)
    else:
        out = rgb
        l2 = _luma(out)[..., None]
        out = l2 + (out - l2) * cfg.saturation
    out = np.clip(out * cfg.brightness, 0, 1)
    return out ** 2.2                   # sRGB -> linear


# ----------------------------------------------------------------------- depth
def _relief(rgb, mask, cfg):
    """Relief 0..1 mixing luminance, a rounded dome and edge emphasis."""
    rows, cols = mask.shape
    wl, wd, we = cfg.depth_weights
    lum = cv2.GaussianBlur(_luma(rgb), (0, 0), 1.0)
    vals = lum[mask] if mask.any() else lum.ravel()
    lo, hi = np.percentile(vals, [2, 98])
    lumn = np.clip((lum - lo) / (hi - lo + 1e-6), 0, 1)
    lumn = cv2.GaussianBlur(lumn, (0, 0), 1.2)

    padded = np.pad(mask.astype(np.uint8), 1)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    rim = max(3.0, 0.12 * max(cols, rows))
    dome = np.sin(np.clip(dist / rim, 0, 1) * np.pi / 2)

    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy)
    e95 = np.percentile(edge[mask], 95) if mask.any() else 1.0
    edge = cv2.GaussianBlur(np.clip(edge / (e95 + 1e-6), 0, 1), (0, 0), 0.8)

    total = max(wl + wd + we, 1e-6)
    rel = (wl * lumn + wd * dome + we * edge) / total
    rel = rel * (0.3 + 0.7 * dome)
    rel = cv2.GaussianBlur(rel, (0, 0), 0.9)
    if mask.any():
        r = rel[mask]
        rel = np.clip((rel - r.min()) / (r.max() - r.min() + 1e-6), 0, 1)
    return rel.astype(np.float32)


# ------------------------------------------------------------------ voxel build
def _build_voxels(rgb, alpha, cfg, cols, rows):
    rgb_r, a_r = _resample(rgb, alpha, cols, rows)
    mask = _build_mask(rgb_r, a_r, cfg)
    if mask.sum() < 4:
        raise ValueError("Image has (almost) no visible pixels after masking.")
    color = _apply_color_mode(rgb_r, cfg).astype(np.float32)

    pitch = cfg.structure_size / max(cols, rows)
    layers = int(np.clip(round(cfg.image_depth * cfg.structure_size / pitch), 1, 28))
    rel = _relief(rgb_r, mask, cfg)
    h = 1 + np.rint(rel * (layers - 1)).astype(np.int32)       # front layer 1..layers
    H = np.where(mask, h, 0)

    jj, ii = np.nonzero(mask)
    hh = h[jj, ii]
    cc = color[jj, ii]

    pos_i, col_list, kinds = [(ii, jj, hh)], [cc], [np.zeros(len(ii), np.uint8)]

    # side walls: fill exposed cliffs (and the outline down to the back plate)
    Hp = np.pad(H, 1)
    cap_int = 4
    f_key, f_src, f_lay = [], [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = Hp[1 + jj + dy, 1 + ii + dx]
        missing = nb == 0
        lower = np.where(missing, 1, nb + 1)
        lower = np.maximum(lower, hh - np.where(missing, layers, cap_int))
        for k in range(1, layers + 1):
            layer = hh - k
            idx = np.nonzero((layer >= lower) & (layer >= 1))[0]
            if len(idx) == 0:
                break
            f_key.append((layer[idx].astype(np.int64) * rows + jj[idx]) * cols + ii[idx])
            f_src.append(idx)
            f_lay.append(layer[idx])
    if f_key:
        _, first = np.unique(np.concatenate(f_key), return_index=True)
        src = np.concatenate(f_src)[first]
        lay = np.concatenate(f_lay)[first].astype(np.int32)
        pos_i.append((ii[src], jj[src], lay))
        col_list.append(cc[src] * 0.85)
        kinds.append(np.ones(len(src), np.uint8))

    if cfg.solid_back:
        pos_i.append((ii, jj, np.zeros_like(hh)))
        col_list.append(cc * cfg.back_dim)
        kinds.append(np.full(len(ii), 2, np.uint8))

    I = np.concatenate([p[0] for p in pos_i]).astype(np.float32)
    J = np.concatenate([p[1] for p in pos_i]).astype(np.float32)
    L = np.concatenate([p[2] for p in pos_i]).astype(np.float32)
    positions = np.stack([(I - (cols - 1) / 2) * pitch,
                          ((rows - 1) / 2 - J) * pitch,
                          (L - layers / 2) * pitch], axis=1).astype(np.float32)
    colors = np.concatenate(col_list).astype(np.float32)
    kind = np.concatenate(kinds)
    half = (positions.max(0) - positions.min(0)) / 2 + pitch / 2
    return VoxelData(positions, colors, kind, float(pitch), (cols, rows, layers), half.astype(np.float32))


def process_image(cfg) -> VoxelData:
    rgb, alpha = load_image(cfg.image_path, cfg.max_image_side)
    h, w = alpha.shape
    aspect = w / h
    coverage = max(float((alpha >= cfg.alpha_threshold).mean()), 0.02)
    # Iteratively pick a grid resolution so the *total* voxel count lands near the target.
    n_front = cfg.num_particles / (2.2 if cfg.solid_back else 1.2)
    data = None
    for _ in range(4):
        cols = max(8, int(round(np.sqrt(n_front / coverage * aspect))))
        rows = max(8, int(round(cols / aspect)))
        data = _build_voxels(rgb, alpha, cfg, cols, rows)
        err = data.count / cfg.num_particles
        if 0.93 < err < 1.07:
            break
        n_front /= err
    return data
