"""
3D ASCII & Pixel-Snow Renderer (NumPy + Glyph Atlas + Fast HDR Bloom).

Renders:
  - 3-layer falling pixel snow (distant stars/flakes, mid swaying snow, near foreground snow)
  - Vectorized Z-buffered 3D ASCII point cloud with falling sparks & landing flash
  - Optional 5-point radiating star topper, typewriter bottom message, minimal HUD
  - Crisp glyph atlas blitting + 2-scale HDR bloom halo + shoulder roll-off
"""
import math
from typing import Tuple

import cv2
import numpy as np

from .ascii_scene import CHAR_TO_IDX, GLYPHS, SPARK_IDX, AsciiPointCloud, char_idx
from .camera import Camera


# ----------------------------------------------------------------- glyph atlas
class GlyphAtlas:
    """Pre-renders every glyph in GLYPHS to a (N, ch, cw) float32 mask in 0..1."""

    def __init__(self, glyphs, font_px: int):
        self.glyphs = glyphs
        self.font_px = max(7, int(font_px))
        masks, cw, ch = self._build_pygame(glyphs, self.font_px)
        if masks is None:
            masks, cw, ch = self._build_pil(glyphs, self.font_px)
        self.cw = cw
        self.ch = ch
        self.atlas = masks  # (num_glyphs, ch, cw) float32

    @staticmethod
    def _build_pygame(glyphs, font_px: int):
        try:
            import pygame
            if not pygame.font.get_init():
                pygame.font.init()
            font = None
            for name in ("consolas", "cascadiamono", "dejavusansmono",
                         "jetbrainsmono", "couriernew", "monospace"):
                path = pygame.font.match_font(name)
                if path:
                    font = pygame.font.Font(path, font_px)
                    break
            if font is None:
                font = pygame.font.SysFont("consolas,couriernew,monospace", font_px)

            mw, _ = font.size("M")
            cw = max(5, int(mw))
            ch = max(8, int(round(font_px * 1.42)))
            masks = np.zeros((len(glyphs), ch, cw), dtype=np.float32)

            for i, g in enumerate(glyphs):
                if g == " ":
                    continue
                surf = font.render(g, True, (255, 255, 255))
                arr = pygame.surfarray.array3d(surf).transpose(1, 0, 2)  # (gh, gw, 3)
                gh, gw = arr.shape[:2]
                gray = arr[..., 0].astype(np.float32) / 255.0
                # Center horizontally and vertically inside (ch, cw)
                dx = (cw - gw) // 2
                dy = (ch - gh) // 2
                sx0, sx1 = max(0, -dx), min(gw, cw - dx)
                sy0, sy1 = max(0, -dy), min(gh, ch - dy)
                tx0, tx1 = max(0, dx), max(0, dx) + (sx1 - sx0)
                ty0, ty1 = max(0, dy), max(0, dy) + (sy1 - sy0)
                if tx1 > tx0 and ty1 > ty0:
                    masks[i, ty0:ty1, tx0:tx1] = gray[sy0:sy1, sx0:sx1]
            return masks, cw, ch
        except Exception:
            return None, 0, 0

    @staticmethod
    def _build_pil(glyphs, font_px: int):
        from PIL import Image, ImageDraw, ImageFont

        font = None
        for fname in (
            "consola.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "C:/Windows/Fonts/lucon.ttf",
            "DejaVuSansMono.ttf",
            "cour.ttf",
            "LiberationMono-Regular.ttf",
        ):
            try:
                font = ImageFont.truetype(fname, font_px)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()

        probe = Image.new("L", (font_px * 3, font_px * 3), 0)
        pdraw = ImageDraw.Draw(probe)
        ref = pdraw.textbbox((0, 0), "M|g_", font=font)
        m_box = pdraw.textbbox((0, 0), "M", font=font)
        ref_h = max(6, ref[3] - ref[1])
        cw = max(5, int(math.ceil(max(font.getlength("M"), m_box[2] - m_box[0]))))
        ch = max(8, int(round(max(font_px * 1.38, ref_h + 2))))
        oy_base = (ch - ref_h) // 2 - ref[1]

        masks = np.zeros((len(glyphs), ch, cw), dtype=np.float32)

        for i, g in enumerate(glyphs):
            if g == " ":
                continue
            im = Image.new("L", (cw, ch), 0)
            draw = ImageDraw.Draw(im)
            bbox = draw.textbbox((0, 0), g, font=font)
            gw = bbox[2] - bbox[0]
            ox = (cw - gw) // 2 - bbox[0]
            draw.text((ox, oy_base), g, fill=255, font=font)
            masks[i] = np.asarray(im, dtype=np.float32) / 255.0
        return masks, cw, ch


# ------------------------------------------------------------------ pixel snow
class SnowField:
    """Three depth layers of crisp falling ASCII snow + twinkling ice dust."""

    def __init__(self, cols: int, rows: int, density: float, speed_mul: float, seed: int):
        rng = np.random.default_rng(seed + 99)
        self.cols = cols
        self.rows = rows
        n = max(60, int(round(cols * rows * 0.055 * max(density, 0.1))))
        self.n = n

        self.x0 = rng.uniform(0.0, float(cols), n).astype(np.float32)
        self.y0 = rng.uniform(0.0, float(rows), n).astype(np.float32)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        self.sway_amp = rng.uniform(0.35, 1.65, n).astype(np.float32)
        self.sway_freq = rng.uniform(0.55, 1.45, n).astype(np.float32)
        self.wind = rng.uniform(0.35, 1.15, n).astype(np.float32)

        # Layer assignment: 0 = far (55%), 1 = mid (30%), 2 = near foreground (15%)
        r = rng.random(n)
        self.layer = np.where(r < 0.55, 0, np.where(r < 0.85, 1, 2)).astype(np.int32)

        spd = np.where(
            self.layer == 0, rng.uniform(2.5, 4.8, n),
            np.where(self.layer == 1, rng.uniform(5.2, 9.2, n), rng.uniform(9.5, 15.5, n))
        ) * max(speed_mul, 0.1)
        self.speed = spd.astype(np.float32)

        far_ch = np.array([char_idx(c) for c in ".,`'"], dtype=np.int32)
        mid_ch = np.array([char_idx(c) for c in ".:-+*"], dtype=np.int32)
        near_ch = np.array([char_idx(c) for c in "*+o✦."], dtype=np.int32)

        ch = np.empty(n, dtype=np.int32)
        m0 = self.layer == 0
        m1 = self.layer == 1
        m2 = self.layer == 2
        ch[m0] = far_ch[rng.integers(0, len(far_ch), int(m0.sum()))]
        ch[m1] = mid_ch[rng.integers(0, len(mid_ch), int(m1.sum()))]
        ch[m2] = near_ch[rng.integers(0, len(near_ch), int(m2.sum()))]
        self.char_idx = ch

        # Linear RGB colours for crisp cool icy snow
        col = np.zeros((n, 3), dtype=np.float32)
        tint = rng.uniform(0.0, 1.0, n)
        cool_ice = np.array([0.74, 0.84, 1.00], dtype=np.float32)
        warm_snow = np.array([0.96, 0.97, 1.00], dtype=np.float32)
        base_c = cool_ice[None, :] * (1.0 - tint[:, None]) + warm_snow[None, :] * tint[:, None]
        lum = np.where(
            self.layer == 0, rng.uniform(0.06, 0.16, n),
            np.where(self.layer == 1, rng.uniform(0.24, 0.48, n), rng.uniform(0.62, 1.05, n))
        )
        col = base_c * lum[:, None]
        self.color = col.astype(np.float32)

    def positions(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.mod(self.x0 + self.wind * t + self.sway_amp * np.sin(t * self.sway_freq + self.phase),
                   float(self.cols)).astype(np.int32)
        y = np.mod(self.y0 + self.speed * t, float(self.rows)).astype(np.int32)
        x = np.clip(x, 0, self.cols - 1)
        y = np.clip(y, 0, self.rows - 1)
        tw = (0.72 + 0.28 * np.sin(t * 2.4 + self.phase * 3.0)).astype(np.float32)
        return x, y, tw


# --------------------------------------------------------------- ascii engine
def choose_font_px(cfg, size: Tuple[int, int]) -> int:
    w, _ = size
    if cfg.ascii_cols > 0:
        return max(7, int(round((w / cfg.ascii_cols) * 1.62)))
    if cfg.font_size > 0:
        return cfg.font_size
    base = 14 if cfg.demo == "tree" else 11
    return max(8, int(round(base * (w / 720.0))))


class AsciiRenderer:
    """Fast CPU-vectorized 3D ASCII + Pixel-Snow renderer with HDR bloom."""

    def __init__(self, cfg, cloud: AsciiPointCloud, size: Tuple[int, int]):
        self.cfg = cfg
        self.cloud = cloud
        self.size = size  # (W, H)
        font_px = choose_font_px(cfg, size)
        self.atlas_obj = GlyphAtlas(GLYPHS, font_px)
        self.atlas = self.atlas_obj.atlas
        self.cw = self.atlas_obj.cw
        self.ch = self.atlas_obj.ch

        w, h = size
        self.cols = max(20, w // self.cw)
        self.rows = max(16, h // self.ch)
        self.canvas_w = self.cols * self.cw
        self.canvas_h = self.rows * self.ch
        self.ox = (w - self.canvas_w) // 2
        self.oy = (h - self.canvas_h) // 2

        self.camera = Camera(self.canvas_w / max(self.canvas_h, 1), cfg.camera_fov)
        self.snow = SnowField(self.cols, self.rows, cfg.snow_density, cfg.snow_speed, cfg.seed)

        # Precompute subtle midnight background canvas with gentle radial vignette
        yy, xx = np.mgrid[0:self.canvas_h, 0:self.canvas_w].astype(np.float32)
        u = (xx / max(self.canvas_w, 1)) * 2.0 - 1.0
        v = (yy / max(self.canvas_h, 1)) * 2.0 - 1.0
        vig = np.clip(1.0 - 0.38 * (u * u + v * v), 0.25, 1.0)[..., None]
        self.bg_canvas = (np.array([0.0022, 0.0028, 0.0046], dtype=np.float32)[None, None, :] * vig)

        # Pre-allocate per-frame grids
        self.char_grid = np.zeros((self.rows, self.cols), dtype=np.int32)
        self.color_grid = np.zeros((self.rows, self.cols, 3), dtype=np.float32)
        self.zbuf = np.full((self.rows, self.cols), 1e9, dtype=np.float32)

    def _put_text(self, row: int, col: int, text: str, color_lin: np.ndarray):
        if row < 0 or row >= self.rows:
            return
        for i, ch in enumerate(text):
            c = col + i
            if 0 <= c < self.cols and ch != " ":
                self.char_grid[row, c] = CHAR_TO_IDX.get(ch, CHAR_TO_IDX[" "])
                self.color_grid[row, c] = color_lin

    def _draw_star_rays(self, st, proj_view, focal, aspect):
        star = self.cloud.special_star
        if not star:
            return
        form_dur = max(st.formation_time, 0.5)
        t_land = star["grow_t"] * form_dur
        if st.form_time < t_land:
            return
        dt = st.form_time - t_land
        flash = math.exp(-dt * 2.4)
        p = np.append(star["pos"], 1.0).astype(np.float32)
        pv = self.camera.view @ p
        z = -float(pv[2])
        if z <= 0.2:
            return
        ndc_x = (float(pv[0]) * focal / aspect) / z
        ndc_y = (float(pv[1]) * focal) / z
        scol = int(round((ndc_x * 0.5 + 0.5) * self.cols - 0.5))
        srow = int(round((0.5 - ndc_y * 0.5) * self.rows - 0.5))
        if not (0 <= scol < self.cols and 0 <= srow < self.rows):
            return

        gold = np.array([1.0, 0.72, 0.10], dtype=np.float32)
        white = np.array([1.35, 1.35, 1.28], dtype=np.float32)
        power = 1.0 + 1.8 * flash
        ray_chars = "|/-\\|/-\\"
        reach_max = 1.2 + 2.8 * flash
        for k in range(8):
            ang = 2.0 * math.pi * k / 8.0 + 0.08 * math.sin(st.time * 1.4)
            if math.sin(ang) < -0.55 and k not in (0, 4):
                continue
            for r in np.arange(0.9, reach_max, 0.65):
                x = int(round(scol + math.cos(ang) * r * 1.35))
                y = int(round(srow - math.sin(ang) * r * 0.85))
                if 0 <= x < self.cols and 0 <= y < self.rows:
                    col_r = (gold * (1.0 - flash * 0.6) + white * (flash * 0.6)) * power * max(0.35, 1.0 - r / (reach_max + 0.5))
                    self.char_grid[y, x] = char_idx(ray_chars[k])
                    self.color_grid[y, x] = col_r
        self.char_grid[srow, scol] = char_idx("✦")
        self.color_grid[srow, scol] = white * (1.1 + 1.4 * flash)

    def render_frame(self, st, out_fade: float = 1.0) -> np.ndarray:
        """Render one complete frame as an (H, W, 3) uint8 RGB image."""
        cfg = self.cfg
        cloud = self.cloud
        cols, rows = self.cols, self.rows

        self.char_grid.fill(0)
        self.color_grid.fill(0.0)
        self.zbuf.fill(1e9)

        # 1. Snow layer 0 & 1 (background & mid-depth snow)
        sx, sy, stw = self.snow.positions(st.time)
        bg_mask = self.snow.layer < 2
        if bg_mask.any():
            bx, by = sx[bg_mask], sy[bg_mask]
            b_col = self.snow.color[bg_mask] * stw[bg_mask, None] * st.fade
            b_chr = self.snow.char_idx[bg_mask]
            b_z = np.where(self.snow.layer[bg_mask] == 0, 500.0, st.distance * 1.15).astype(np.float32)
            b_cell = by * cols + bx
            order = np.lexsort((b_z, b_cell))
            cs = b_cell[order]
            first = np.empty(len(cs), dtype=bool)
            first[0] = True
            first[1:] = cs[1:] != cs[:-1]
            win = order[first]
            wr, wc = by[win], bx[win]
            self.zbuf[wr, wc] = b_z[win]
            self.char_grid[wr, wc] = b_chr[win]
            self.color_grid[wr, wc] = b_col[win]

        # 2. 3D Point cloud formation & projection
        self.camera.update(st.azimuth, st.elevation, st.distance, st.target)
        view = self.camera.view
        aspect = self.canvas_w / max(self.canvas_h, 1)
        focal = 1.0 / math.tan(math.radians(cfg.camera_fov) * 0.5)

        form_dur = max(st.formation_time, 0.5)
        t_land = cloud.grow_t * form_dur
        t_start = t_land - cloud.fall_dur
        active = st.form_time > t_start

        visible_letters = 0
        if active.any():
            idx_a = np.nonzero(active)[0]
            u = np.clip((st.form_time - t_start[idx_a]) / cloud.fall_dur[idx_a], 0.0, 1.0)
            sy_ease = 1.0 - (1.0 - u) ** 3

            pos_a = cloud.pos[idx_a].copy()
            seed_a = cloud.seed[idx_a]
            hy = float(cloud.half_extent[1])

            # In-flight particles descend & swirl gently from snowy void into slot
            flying = u < 0.999
            if flying.any():
                f_sy = sy_ease[flying]
                f_seed = seed_a[flying]
                drop_h = (0.28 + 0.34 * f_seed) * (2.0 * hy)
                ang = cfg.swirl * ((1.0 - f_sy) ** 2) * (0.45 + f_seed)
                ca, sa = np.cos(ang), np.sin(ang)
                spread = 1.0 + (cfg.shower_spread - 1.0) * (1.0 - f_sy)
                ox = pos_a[flying, 0] * spread
                oz = pos_a[flying, 2] * spread
                rx = ca * ox - sa * oz + np.sin(st.time * 2.5 + f_seed * 25.0) * 0.18 * (1.0 - f_sy)
                rz = sa * ox + ca * oz + np.cos(st.time * 2.1 + f_seed * 19.0) * 0.18 * (1.0 - f_sy)
                pos_a[flying, 0] = rx
                pos_a[flying, 1] += drop_h * (1.0 - f_sy)
                pos_a[flying, 2] = rz

            # View transform
            pv = pos_a @ view[:3, :3].T + view[:3, 3]
            z_cam = -pv[:, 2]
            in_front = z_cam > 0.25
            if in_front.any():
                pv = pv[in_front]
                z_cam = z_cam[in_front]
                u = u[in_front]
                idx_v = idx_a[in_front]
                pos_v = pos_a[in_front]

                ndc_x = (pv[:, 0] * (focal / aspect)) / z_cam
                ndc_y = (pv[:, 1] * focal) / z_cam
                col = np.rint((ndc_x * 0.5 + 0.5) * cols - 0.5).astype(np.int32)
                row = np.rint((0.5 - ndc_y * 0.5) * rows - 0.5).astype(np.int32)
                in_box = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)

                if in_box.any():
                    col = col[in_box]
                    row = row[in_box]
                    z_cam = z_cam[in_box]
                    u = u[in_box]
                    idx_v = idx_v[in_box]
                    pos_v = pos_v[in_box]

                    # Compute appearance: in-flight icy spark -> landing flash -> true colour + twinkle
                    base_c = cloud.color[idx_v]
                    seed_v = cloud.seed[idx_v]
                    dt_land = np.maximum(st.form_time - t_land[idx_v], 0.0)
                    settled = u >= 0.999
                    flash = np.where(settled, np.exp(-dt_land * 3.0), 0.0).astype(np.float32)

                    tw = 1.0 + cloud.twinkle_amp[idx_v] * cfg.shimmer * np.sin(
                        st.time * cloud.twinkle_spd[idx_v] + seed_v * 31.4
                    )
                    wave = np.where(
                        settled,
                        np.exp(-((pos_v[:, 1] - st.wave_y) / 0.85) ** 2),
                        0.0,
                    ).astype(np.float32)

                    spark_c = (0.35 * base_c + 0.65 * np.array([0.85, 0.94, 1.15], np.float32)) * 1.35
                    settled_c = (
                        base_c * np.maximum(tw, 0.25)[:, None]
                        + (base_c * 0.75 + 0.75) * flash[:, None]
                        + (base_c * 0.50 + 0.10) * wave[:, None]
                    )
                    blend = np.clip((u - 0.85) / 0.15, 0.0, 1.0)[:, None]
                    pt_col = (spark_c * (1.0 - blend) + settled_c * blend) * st.fade

                    # Glyph selection: spark chars in flight or bright flash, otherwise target glyph
                    sp_pick = SPARK_IDX[((seed_v * 17.0 + st.time * 9.0).astype(np.int32)) % len(SPARK_IDX)]
                    pt_chr = np.where((u < 0.92) | (flash > 0.48), sp_pick, cloud.char_idx[idx_v])

                    # Exact vectorized Z-buffer winner per (row, col)
                    cell = row * cols + col
                    order = np.lexsort((z_cam, cell))
                    cs = cell[order]
                    first = np.empty(len(cs), dtype=bool)
                    first[0] = True
                    first[1:] = cs[1:] != cs[:-1]
                    win = order[first]

                    wr, wc, wz = row[win], col[win], z_cam[win]
                    z_ok = wz < self.zbuf[wr, wc]
                    if z_ok.any():
                        wr, wc, wz = wr[z_ok], wc[z_ok], wz[z_ok]
                        win = win[z_ok]
                        self.zbuf[wr, wc] = wz
                        self.char_grid[wr, wc] = pt_chr[win]
                        self.color_grid[wr, wc] = pt_col[win]
                        visible_letters = int(len(win))

        # 3. Star topper rays (when present)
        self._draw_star_rays(st, view, focal, aspect)

        # 4. Foreground snow layer 2 (drifts in front of the 3D subject)
        fg_mask = self.snow.layer == 2
        if fg_mask.any():
            fx, fy = sx[fg_mask], sy[fg_mask]
            f_col = self.snow.color[fg_mask] * stw[fg_mask, None] * st.fade
            f_chr = self.snow.char_idx[fg_mask]
            self.char_grid[fy, fx] = f_chr
            self.color_grid[fy, fx] = np.maximum(self.color_grid[fy, fx] * 0.35 + f_col, f_col)

        # 5. Optional typewriter message at bottom
        msg = cfg.message.strip() or cloud.default_message
        if msg and st.time >= st.t_form1:
            spaced = " ".join(msg) if "  " not in msg else msg
            shown = min(len(spaced), int((st.time - st.t_form1) * 14))
            m_row = rows - 4 if cfg.show_hud else rows - 2
            m_col = max(1, (cols - len(spaced)) // 2)
            palette = (
                np.array([0.92, 0.16, 0.18], np.float32),
                np.array([0.96, 0.78, 0.22], np.float32),
                np.array([0.24, 0.82, 0.42], np.float32),
            )
            for i, ch in enumerate(spaced[:shown]):
                if ch != " ":
                    c_m = palette[int(st.time * 2.0 + i * 0.45) % 3] * (0.85 + 0.20 * math.sin(st.time * 3.0 + i))
                    self._put_text(m_row, m_col + i, ch, c_m * st.fade)

        # 6. Minimal HUD matching reference video
        if cfg.show_hud:
            gold_hud = np.array([0.80, 0.48, 0.04], np.float32) * st.fade
            dim_hud = np.array([0.26, 0.35, 0.48], np.float32) * st.fade
            t_str = f"• t {st.time:05.2f}s"
            self._put_text(1, max(1, cols - len(t_str) - 2), t_str, gold_hud)

            r_bottom = rows - 2
            if cfg.label:
                self._put_text(r_bottom - 2, 2, cfg.label, dim_hud)
            self._put_text(r_bottom - 1, 2, f"rotation {st.rotation_deg:5.1f}°", dim_hud)
            self._put_text(r_bottom, 2, f"letters {visible_letters:,}", dim_hud)

        # 7. Vectorized glyph atlas blitting + HDR bloom halo + tone mapping
        glyphs = self.atlas[self.char_grid]  # (rows, cols, ch, cw)
        img = glyphs[..., None] * self.color_grid[:, :, None, None, :]
        img = img.transpose(0, 2, 1, 3, 4).reshape(self.canvas_h, self.canvas_w, 3)
        img += self.bg_canvas * st.fade

        if cfg.bloom_strength > 0.01:
            thresh = cfg.bloom_threshold * 0.52
            bright = np.maximum(img - thresh, 0.0)
            bw2, bh2 = max(self.canvas_w // 2, 4), max(self.canvas_h // 2, 4)
            bw4, bh4 = max(self.canvas_w // 4, 4), max(self.canvas_h // 4, 4)
            b2 = cv2.GaussianBlur(cv2.resize(bright, (bw2, bh2), interpolation=cv2.INTER_AREA), (0, 0), 1.8)
            b4 = cv2.GaussianBlur(cv2.resize(bright, (bw4, bh4), interpolation=cv2.INTER_AREA), (0, 0), 4.8)
            bloom = (
                cv2.resize(b2, (self.canvas_w, self.canvas_h), interpolation=cv2.INTER_LINEAR) * 0.30
                + cv2.resize(b4, (self.canvas_w, self.canvas_h), interpolation=cv2.INTER_LINEAR) * 0.85
            )
            img += bloom * (cfg.bloom_strength * st.glow)

        # Soft highlight roll-off + gamma
        over = np.maximum(img - 0.82, 0.0)
        img = np.minimum(img, 0.82) + 0.18 * np.tanh(over / 0.25)
        img = np.power(np.clip(img, 0.0, 1.0), 1.0 / 2.2) * out_fade

        u8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
        w, h = self.size
        if self.canvas_w == w and self.canvas_h == h:
            return u8
        out = np.full((h, w, 3), 8, dtype=np.uint8)
        out[self.oy:self.oy + self.canvas_h, self.ox:self.ox + self.canvas_w] = u8
        return out
