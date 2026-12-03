"""
3D ASCII point-cloud scene builders (image relief + Christmas tree demo).

Every point carries:
  - 3D world position (y-up, centred around origin)
  - linear RGB colour
  - glyph index into GLYPHS
  - bottom-up grow_t (0..1), individual fall duration, random seed
  - twinkle amplitude/speed & light/occluder flags
"""
from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from .image_processor import _apply_color_mode, _build_mask, _luma, _relief, _resample, load_image

# Shared glyph table: printable ASCII 32..126 + extra UI/spark symbols
GLYPHS = [chr(c) for c in range(32, 127)] + ["•", "✦", "°"]
CHAR_TO_IDX = {ch: i for i, ch in enumerate(GLYPHS)}

# Visible density ramp from lightest speck to heaviest block (never empty space)
DENSITY_RAMP = ".,-~:;=!*#$@"
DENSITY_IDX = np.array([CHAR_TO_IDX[c] for c in DENSITY_RAMP], dtype=np.int32)

# Spark / snow characters used while particles are in flight or flashing
SPARK_IDX = np.array([CHAR_TO_IDX[c] for c in ".*+✦#@"], dtype=np.int32)
EDGE_IDX = np.array([CHAR_TO_IDX[c] for c in "-/|\\"], dtype=np.int32)


def char_idx(ch: str) -> int:
    return CHAR_TO_IDX.get(ch, CHAR_TO_IDX["*"])


@dataclass
class AsciiPointCloud:
    pos: np.ndarray              # (N, 3) float32
    color: np.ndarray            # (N, 3) float32 linear RGB
    char_idx: np.ndarray         # (N,) int32
    grow_t: np.ndarray           # (N,) float32 in 0..1
    fall_dur: np.ndarray         # (N,) float32 seconds of pre-landing drop
    seed: np.ndarray             # (N,) float32 in 0..1
    twinkle_amp: np.ndarray      # (N,) float32
    twinkle_spd: np.ndarray      # (N,) float32
    is_light: np.ndarray         # (N,) bool
    occluder: np.ndarray         # (N,) bool (inner/back points that write depth)
    half_extent: np.ndarray      # (3,) float32
    special_star: Optional[dict] = None
    default_message: str = ""
    is_360: bool = False

    @property
    def count(self) -> int:
        return len(self.pos)


# ----------------------------------------------------------------- image scene
def _soft_vignette_mask(gx: int, gy: int, soft_edge: float) -> np.ndarray:
    """Smooth squircle-oval falloff in 0..1 so photo borders melt into snow."""
    if soft_edge <= 0:
        return np.ones((gy, gx), np.float32)
    u = np.linspace(-1.0, 1.0, gx, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, gy, dtype=np.float32)[:, None]
    r = 0.42 * np.maximum(np.abs(u), np.abs(v)) + 0.58 * np.hypot(u, v)
    t = np.clip((1.02 - r) / max(soft_edge * 2.2, 1e-4), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _enhance_for_dark_canvas(rgb: np.ndarray, mask: np.ndarray, cfg) -> np.ndarray:
    """Keep dark hair/fabrics visible and skin/highlights vibrant on #08090c."""
    if cfg.color_mode != "original":
        return _apply_color_mode(rgb, cfg).astype(np.float32)

    lum = _luma(rgb)
    vals = lum[mask] if mask.any() else lum.ravel()
    lo, hi = np.percentile(vals, [2.0, 98.5])
    scale = 1.0 / max(float(hi - lo), 0.08)

    # Gentle shadow lift + S-curve contrast without clipping highlights
    lifted = np.clip((rgb - lo * 0.45) * min(scale, 1.45), 0.0, 1.0)
    out = 0.55 * lifted + 0.45 * rgb
    # Lift deep blacks slightly so dark hair/clothes still read in ASCII
    out = np.power(np.clip(out, 0.0, 1.0), 0.88)
    l2 = _luma(out)[..., None]
    out = l2 + (out - l2) * cfg.saturation
    out = np.clip(out * cfg.brightness, 0.05, 1.0)
    return (out ** 2.2).astype(np.float32)


def build_image_cloud(cfg, cols: int, rows: int, cw: int, ch: int) -> AsciiPointCloud:
    """Convert any PNG/JPG into a sculpted 3D ASCII point cloud with relief & shimmer."""
    rng = np.random.default_rng(cfg.seed)
    rgb, alpha = load_image(cfg.image_path, cfg.max_image_side)
    h, w = alpha.shape
    aspect = w / max(h, 1)

    canvas_w, canvas_h = cols * cw, rows * ch
    proj_w = min(0.84 * canvas_w, 0.78 * canvas_h * aspect)
    proj_h = proj_w / max(aspect, 1e-4)
    cover_cols = proj_w / max(cw, 1)
    cover_rows = proj_h / max(ch, 1)

    # 1.25x oversampling prevents pinholes when rotating in 3D
    gx = int(np.clip(round(cover_cols * 1.25), 28, 220))
    gy = int(np.clip(round(cover_rows * 1.25), 28, 220))

    rgb_r, a_r = _resample(rgb, alpha, gx, gy)
    mask = _build_mask(rgb_r, a_r, cfg)
    if mask.sum() < 8:
        raise ValueError("Image has almost no visible pixels after masking.")

    # Apply soft border dissolve only when image isn't already cut out by alpha
    feather = np.ones((gy, gx), np.float32)
    if cfg.soft_edge > 0 and float(mask.mean()) > 0.82:
        feather = _soft_vignette_mask(gx, gy, cfg.soft_edge)
        dither = rng.random((gy, gx)) < (0.10 + 0.90 * feather)
        mask &= (feather > 0.03) & dither

    color_lin = _enhance_for_dark_canvas(rgb_r, mask, cfg)
    color_lin *= (0.30 + 0.70 * feather)[..., None]

    # Relief & subtle 3D curvature
    rel = _relief(rgb_r, mask, cfg)
    u_grid = np.linspace(-1.0, 1.0, gx, dtype=np.float32)[None, :]
    curve = 0.14 * np.cos(u_grid * (np.pi * 0.5))

    if aspect >= 1.0:
        world_w = cfg.structure_size
        world_h = world_w / aspect
    else:
        world_h = cfg.structure_size
        world_w = world_h * aspect
    thickness = cfg.image_depth * max(world_w, world_h)

    # Luminance, local detail, and edge orientation -> expressive ASCII glyph
    lum = _luma(rgb_r)
    vals = lum[mask]
    lo, hi = np.percentile(vals, [3.0, 97.0])
    lum_n = np.clip((lum - lo) / max(float(hi - lo), 1e-5), 0.0, 1.0)
    blur = cv2.GaussianBlur(lum, (0, 0), 2.2)
    detail = np.clip((lum - blur) * 2.2, -0.25, 0.35)

    sgx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(sgx, sgy)
    g92 = float(np.percentile(grad[mask], 92)) if mask.any() else 1.0
    edge_n = np.clip(grad / max(g92, 1e-5), 0.0, 1.0)

    dens = np.clip(0.16 + 0.74 * lum_n + detail + 0.25 * edge_n, 0.08, 1.0)
    r_idx = np.rint(dens * (len(DENSITY_IDX) - 1)).astype(np.int32)
    glyph_map = DENSITY_IDX[r_idx]

    if cfg.edge_boost > 0:
        # Tangent angle along edges -> -, /, |, \
        ang = (np.arctan2(sgy, sgx) + np.pi * 0.5) % np.pi
        dir_bin = np.rint(ang / (np.pi / 4.0)).astype(np.int32) % 4
        use_edge = (edge_n > (0.78 - 0.30 * cfg.edge_boost)) & (lum_n > 0.14)
        glyph_map = np.where(use_edge, EDGE_IDX[dir_bin], glyph_map)

    jj, ii = np.nonzero(mask)
    px = (ii / max(gx - 1, 1) - 0.5) * world_w
    py = (0.5 - jj / max(gy - 1, 1)) * world_h
    pz = (rel[jj, ii] * 0.86 + curve[0, ii]) * thickness - 0.35 * thickness

    front_pos = np.stack([px, py, pz], axis=1).astype(np.float32)
    front_col = color_lin[jj, ii].astype(np.float32)
    front_chr = glyph_map[jj, ii].astype(np.int32)
    front_occ = np.zeros(len(jj), dtype=bool)

    # Highlight sparkle on bright pixels
    bright_mask = lum_n[jj, ii] > 0.74
    front_tw_amp = np.where(bright_mask, 0.20 + 0.35 * rng.random(len(jj)), 0.0).astype(np.float32)
    front_is_light = bright_mask & (rng.random(len(jj)) < 0.35)

    pos_parts = [front_pos]
    col_parts = [front_col]
    chr_parts = [front_chr]
    occ_parts = [front_occ]
    tw_parts = [front_tw_amp]
    lt_parts = [front_is_light]

    # Solid dimmed back plate + side rim so 3D rotation never looks hollow
    if cfg.solid_back:
        back_pos = front_pos.copy()
        back_pos[:, 2] = front_pos[:, 2] - 0.32 * thickness
        pos_parts.append(back_pos)
        col_parts.append((front_col * cfg.back_dim).astype(np.float32))
        chr_parts.append(front_chr)
        occ_parts.append(np.ones(len(jj), dtype=bool))
        tw_parts.append(np.zeros(len(jj), dtype=np.float32))
        lt_parts.append(np.zeros(len(jj), dtype=bool))

        # Mid-wall layer on boundary pixels
        mp = np.pad(mask.astype(np.uint8), 1)
        interior = (mp[1:-1, 1:-1] & mp[:-2, 1:-1] & mp[2:, 1:-1] & mp[1:-1, :-2] & mp[1:-1, 2:]).astype(bool)
        rim_idx = np.nonzero(~interior[jj, ii])[0]
        if len(rim_idx) > 0:
            mid_pos = front_pos[rim_idx].copy()
            mid_pos[:, 2] -= 0.16 * thickness
            pos_parts.append(mid_pos)
            col_parts.append((front_col[rim_idx] * 0.72).astype(np.float32))
            chr_parts.append(front_chr[rim_idx])
            occ_parts.append(np.ones(len(rim_idx), dtype=bool))
            tw_parts.append(np.zeros(len(rim_idx), dtype=np.float32))
            lt_parts.append(np.zeros(len(rim_idx), dtype=bool))

    pos = np.concatenate(pos_parts, axis=0)
    col = np.concatenate(col_parts, axis=0)
    chrs = np.concatenate(chr_parts, axis=0)
    occ = np.concatenate(occ_parts, axis=0)
    tw_amp = np.concatenate(tw_parts, axis=0)
    is_lt = np.concatenate(lt_parts, axis=0)

    n = len(pos)
    ymin, ymax = float(pos[:, 1].min()), float(pos[:, 1].max())
    ynorm = (pos[:, 1] - ymin) / max(ymax - ymin, 1e-5)
    wave = 0.04 * np.sin(pos[:, 0] * 1.4) + rng.uniform(-0.045, 0.045, n)
    grow_t = np.clip(ynorm * 0.90 + 0.03 + wave, 0.0, 1.0).astype(np.float32)
    fall_dur = rng.uniform(0.32, 0.62, n).astype(np.float32)
    seed = rng.random(n).astype(np.float32)
    tw_spd = rng.uniform(2.0, 5.5, n).astype(np.float32)

    half = np.maximum((pos.max(0) - pos.min(0)) * 0.5, 0.25).astype(np.float32)
    return AsciiPointCloud(
        pos=pos, color=col, char_idx=chrs, grow_t=grow_t, fall_dur=fall_dur,
        seed=seed, twinkle_amp=tw_amp, twinkle_spd=tw_spd, is_light=is_lt,
        occluder=occ, half_extent=half, special_star=None,
        default_message="", is_360=False,
    )


# ------------------------------------------------------------ christmas tree
def _fib_sphere(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + math.sqrt(5.0)) * i
    return np.stack([
        np.sin(phi) * np.cos(theta),
        np.cos(phi),
        np.sin(phi) * np.sin(theta),
    ], axis=1).astype(np.float32)


def build_tree_cloud(cfg) -> AsciiPointCloud:
    """
    3D ASCII Christmas tree matching the reference video:
      - 24 whorls of drooping evergreen needles with snowy tips + dark inner cone
      - Textured bark trunk
      - Gold & silver spiral tinsel garland drooping in swags
      - Red, gold & silver baubles + twinkling fairy lights on branch tips
      - 5 ribbon-wrapped presents at the base + 5-point radiating star topper
    """
    rng = np.random.default_rng(cfg.seed)
    TAU = 2.0 * np.pi
    Y0, Y1, GROUND = -4.0, 4.0, -3.7

    pos_l, col_l, chr_l, tw_amp_l, tw_spd_l, lt_l, occ_l = [], [], [], [], [], [], []

    def add(pts, srgb, chars, tw_a=0.0, tw_s=3.0, is_light=False, occ=False):
        pts = np.asarray(pts, dtype=np.float32)
        m = len(pts)
        if m == 0:
            return
        c = np.asarray(srgb, dtype=np.float32)
        if c.ndim == 1:
            c = np.broadcast_to(c, (m, 3)).copy()
        c_lin = np.power(np.clip(c, 0.0, 1.0), 2.2)
        if isinstance(chars, str):
            idx = np.full(m, char_idx(chars), dtype=np.int32)
        else:
            idx = np.asarray(chars, dtype=np.int32)
        pos_l.append(pts)
        col_l.append(c_lin)
        chr_l.append(idx)
        tw_amp_l.append(np.broadcast_to(np.asarray(tw_a, np.float32), (m,)).copy())
        tw_spd_l.append(np.broadcast_to(np.asarray(tw_s, np.float32), (m,)).copy())
        lt_l.append(np.broadcast_to(np.asarray(is_light, bool), (m,)).copy())
        occ_l.append(np.broadcast_to(np.asarray(occ, bool), (m,)).copy())

    def envelope(y):
        u = np.clip((y - Y0) / (Y1 - Y0), 0.0, 1.0)
        return 3.05 * ((1.0 - u) ** 0.88) + 0.14

    needle_chars = np.array([char_idx(c) for c in "#*+=:~"], dtype=np.int32)
    snow_chars = np.array([char_idx(c) for c in "*+o."], dtype=np.int32)

    # 1. Needles: whorls of drooping branches + snow dust on outer tips
    tips = []
    for i, y in enumerate(np.linspace(Y0 + 0.45, Y1 - 0.10, 24)):
        u = (y - Y0) / (Y1 - Y0)
        R = envelope(y) + 0.06
        nb = int(6 + 13 * (1.0 - u))
        for b in range(nb):
            a = TAU * (b + 0.5 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.85, 1.05)
            n = int(26 + 170 * L)
            s = rng.random(n) ** 0.65
            d = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
            side = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)
            spread = (0.04 + 0.16 * s) * rng.normal(0.0, 1.0, n)
            si = s * L
            p = d[None, :] * si[:, None] + side[None, :] * spread[:, None]
            p[:, 1] = y - 0.08 * si - 0.16 * (si ** 2) + rng.normal(0.0, 0.035, n)

            is_snow = (s > 0.56) & (rng.random(n) < 0.28)
            green = (np.array([0.08, 0.42, 0.14]) +
                     np.array([0.10, 0.34, 0.10]) * rng.random((n, 1)) +
                     np.array([0.0, 0.18, 0.05]) * s[:, None])
            white = np.array([0.82, 0.88, 0.96]) + rng.uniform(0.0, 0.14, (n, 3))

            if (~is_snow).any():
                ch_g = needle_chars[rng.integers(0, len(needle_chars), int((~is_snow).sum()))]
                add(p[~is_snow], green[~is_snow], ch_g, tw_a=0.08)
            if is_snow.any():
                ch_w = snow_chars[rng.integers(0, len(snow_chars), int(is_snow.sum()))]
                add(p[is_snow], white[is_snow], ch_w, tw_a=0.25)

            tip = np.array([d[0] * L, y - 0.08 * L - 0.16 * (L ** 2), d[2] * L], dtype=np.float32)
            tips.append(tip)

    # 2. Dark inner occlusion cone so rear branches stay behind front branches
    m_in = 5200
    yi = Y0 + 0.45 + (Y1 - Y0 - 0.55) * rng.random(m_in)
    phi = rng.random(m_in) * TAU
    ri = envelope(yi) * 0.62
    inner = np.stack([ri * np.cos(phi), yi, ri * np.sin(phi)], axis=1)
    add(inner, np.array([0.04, 0.19, 0.07]), ":", occ=True)

    # 3. Trunk
    m_tr = 950
    yt = GROUND + rng.random(m_tr) * (Y0 + 0.55 - GROUND)
    phit = rng.random(m_tr) * TAU
    rt = 0.40 + 0.08 * rng.random(m_tr)
    trunk = np.stack([rt * np.cos(phit), yt, rt * np.sin(phit)], axis=1)
    bark = (0.72 + 0.28 * np.sin(phit * 6.0 + yt * 3.0))[:, None] * np.array([0.42, 0.24, 0.12])
    add(trunk, bark, "#", occ=True)

    # 4. Tinsel garland: spiral drooping in swags
    u_g = np.linspace(0.0, 1.0, 1800)
    turns = 3.6
    yg = Y0 + 0.55 + (Y1 - Y0 - 0.85) * u_g
    ag = TAU * turns * u_g
    swag = -0.10 * np.abs(np.sin(ag * 2.5))
    rg = envelope(yg) + 0.11
    line = np.stack([rg * np.cos(ag), yg + swag, rg * np.sin(ag)], axis=1)
    gold = np.array([1.0, 0.82, 0.22])
    silver = np.array([0.90, 0.94, 1.00])
    for _ in range(5):
        pts = line + rng.normal(0.0, 0.035, line.shape)
        is_gold = rng.random(len(pts)) < 0.72
        cols_g = np.where(is_gold[:, None], gold, silver)
        ch_t = np.where(is_gold, char_idx("*"), char_idx("+"))
        add(pts, cols_g, ch_t, tw_a=0.45, tw_s=4.5, is_light=True)

    # 5. Baubles (red, gold, silver spheres)
    sph = _fib_sphere(42)
    red_b = np.array([0.95, 0.14, 0.18])
    for k in range(36):
        uk = (k + rng.random()) / 36.0
        yk = Y0 + 0.60 + uk * (Y1 - Y0 - 1.0)
        ak = k * 2.39996 + rng.random() * 0.4
        rk = envelope(yk) + 0.04
        centre = np.array([rk * math.cos(ak), yk, rk * math.sin(ak)], dtype=np.float32)
        rad = 0.14 + 0.08 * (1.0 - uk)
        kind_pick = rng.random()
        col_b = red_b if kind_pick < 0.65 else (gold if kind_pick < 0.85 else silver)
        add(sph * rad + centre, col_b, "@", tw_a=0.35, tw_s=3.5, occ=True)

    # 6. Twinkling fairy lights on branch tips
    tips_arr = np.array(tips, dtype=np.float32)
    pick = rng.choice(len(tips_arr), size=min(130, len(tips_arr)), replace=False)
    bulb = _fib_sphere(10) * 0.055
    warm = np.array([1.0, 0.85, 0.35])
    cool = np.array([0.92, 0.96, 1.0])
    for idx_t in pick:
        c_b = warm if rng.random() < 0.78 else cool
        add(bulb + tips_arr[idx_t], c_b, "*", tw_a=0.95, tw_s=rng.uniform(3.0, 6.5), is_light=True)

    # 7. Presents: wrapped 3D boxes with ribbon & bow around base
    gifts = [
        (-1.45, 0.25, 1.45, 0.85, 0.68, 0.85, (0.92, 0.15, 0.18), gold),
        ( 1.50, -0.35, 1.20, 0.95, 0.75, 0.90, (0.14, 0.72, 0.28), red_b),
        (-1.35, 0.15, -1.35, 0.80, 0.64, 0.80, (0.18, 0.42, 0.95), silver),
        ( 1.25, -0.25, -1.40, 0.78, 0.60, 0.78, (0.95, 0.74, 0.18), red_b),
        ( 0.15, 0.05, 1.85, 0.72, 0.56, 0.72, (0.85, 0.18, 0.48), gold),
    ]
    for gx, ang, gz, bw, bh, bd, box_c, rib_c in gifts:
        ca, sa = math.cos(ang), math.sin(ang)
        R = np.array([[ca, 0.0, -sa], [0.0, 1.0, 0.0], [sa, 0.0, ca]], dtype=np.float32)
        m_g = 650
        # Sample surfaces of the box
        face = rng.integers(0, 6, m_g)
        u_f = rng.uniform(-0.5, 0.5, m_g)
        v_f = rng.uniform(-0.5, 0.5, m_g)
        lx = np.where(face == 0, -0.5, np.where(face == 1, 0.5, u_f))
        ly = np.where(face == 2, -0.5, np.where(face == 3, 0.5, v_f))
        lz = np.where(face == 4, -0.5, np.where(face == 5, 0.5, np.where(face < 2, u_f, v_f)))
        local = np.stack([lx * bw, ly * bh, lz * bd], axis=1)
        is_rib = (np.abs(lx) < 0.08) | (np.abs(lz) < 0.08)
        world = local @ R.T + np.array([gx, GROUND + bh * 0.5, gz], dtype=np.float32)
        cols_box = np.where(is_rib[:, None], np.array(rib_c), np.array(box_c))
        ch_box = np.where(is_rib, char_idx("+"), char_idx("#"))
        add(world, cols_box, ch_box, tw_a=0.15, occ=True)
        # Ribbon bow on top
        bow = _fib_sphere(20) * np.array([0.16, 0.08, 0.16]) + np.array([gx, GROUND + bh + 0.08, gz])
        add(bow, rib_c, "*", tw_a=0.4)

    # 8. Star topper core
    star_y = Y1 + 0.25
    star_pts = _fib_sphere(50) * 0.16 + np.array([0.0, star_y, 0.0], dtype=np.float32)
    add(star_pts, gold, "*", tw_a=0.8, tw_s=5.0, is_light=True)

    pos = np.concatenate(pos_l, axis=0).astype(np.float32)
    col = np.concatenate(col_l, axis=0).astype(np.float32)
    chrs = np.concatenate(chr_l, axis=0).astype(np.int32)
    tw_a = np.concatenate(tw_amp_l, axis=0).astype(np.float32)
    tw_s = np.concatenate(tw_spd_l, axis=0).astype(np.float32)
    is_lt = np.concatenate(lt_l, axis=0).astype(bool)
    occ = np.concatenate(occ_l, axis=0).astype(bool)

    n = len(pos)
    ynorm = np.clip((pos[:, 1] - GROUND) / (Y1 + 0.35 - GROUND), 0.0, 1.0)
    grow_t = np.clip(ynorm * 0.92 + rng.uniform(-0.025, 0.025, n), 0.0, 1.0).astype(np.float32)
    fall_dur = rng.uniform(0.30, 0.55, n).astype(np.float32)
    seed = rng.random(n).astype(np.float32)

    half = np.maximum((pos.max(0) - pos.min(0)) * 0.5, 0.5).astype(np.float32)
    return AsciiPointCloud(
        pos=pos, color=col, char_idx=chrs, grow_t=grow_t, fall_dur=fall_dur,
        seed=seed, twinkle_amp=tw_a, twinkle_spd=tw_s, is_light=is_lt,
        occluder=occ, half_extent=half,
        special_star={"pos": np.array([0.0, star_y, 0.0], dtype=np.float32), "grow_t": 0.97},
        default_message="MERRY CHRISTMAS", is_360=True,
    )
