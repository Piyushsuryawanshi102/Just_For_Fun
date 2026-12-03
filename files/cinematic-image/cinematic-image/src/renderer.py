"""
GPU renderer (ModernGL).

Pipeline per frame
  1. HDR (RGBA16F) MSAA scene buffer: background nebula -> stars -> instanced voxel
     cubes -> additive particle trails -> depth-of-field dust
  2. MSAA resolve
  3. Bloom (threshold + 5-level down/up-sample pyramid)
  4. Composite: bloom, chromatic aberration, highlight roll-off, gamma, vignette, grain
"""
import math

import moderngl
import numpy as np

from . import shaders as S
from .camera import Camera, gl


def _cube_vertices():
    """36 vertices: position, normal, face-uv (for edge glow)."""
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
             ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (0, 0, -1), (1, 0, 0)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]
    out = []
    for n, u, v in faces:
        n, u, v = (np.array(a, np.float32) for a in (n, u, v))
        corners = [(-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)]
        for cu, cv in corners:
            p = n * 0.5 + u * cu * 0.5 + v * cv * 0.5
            out.append(np.concatenate([p, n, [(cu + 1) / 2, (cv + 1) / 2]]))
    return np.array(out, np.float32)


class Renderer:
    def __init__(self, ctx: moderngl.Context, cfg, particles, size, half_extent):
        self.ctx, self.cfg, self.size = ctx, cfg, size
        self.n = particles.count
        w, h = size
        self.px = h / 720.0
        self.camera = Camera(w / h, cfg.camera_fov)
        self.half_extent = half_extent
        self.voxel_pitch = None
        self.rng = np.random.default_rng(cfg.seed + 1)

        ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        P = ctx.program
        self.prog_cube = P(vertex_shader=S.CUBE_VS, fragment_shader=S.CUBE_FS)
        self.prog_trail = P(vertex_shader=S.TRAIL_VS, fragment_shader=S.TRAIL_FS)
        self.prog_star = P(vertex_shader=S.STAR_VS, fragment_shader=S.STAR_FS)
        self.prog_dust = P(vertex_shader=S.DUST_VS, fragment_shader=S.DUST_FS)
        self.prog_bg = P(vertex_shader=S.FS_VS, fragment_shader=S.BG_FS)
        self.prog_down = P(vertex_shader=S.FS_VS, fragment_shader=S.DOWN_FS)
        self.prog_up = P(vertex_shader=S.FS_VS, fragment_shader=S.UP_FS)
        self.prog_comp = P(vertex_shader=S.FS_VS, fragment_shader=S.COMPOSITE_FS)

        # ---- geometry buffers
        cube = ctx.buffer(_cube_vertices().tobytes())
        self.inst = ctx.buffer(particles.tobytes())
        inst_fmt = "3f 3f 3f 4f/i"
        inst_attrs = ("in_target", "in_start", "in_color", "in_params")
        self.vao_cube = ctx.vertex_array(self.prog_cube, [
            (cube, "3f 3f 2f", "in_pos", "in_normal", "in_uv"),
            (self.inst, inst_fmt, *inst_attrs)])
        self.vao_trail = ctx.vertex_array(self.prog_trail, [(self.inst, inst_fmt, *inst_attrs)])

        self._make_stars()
        self._make_dust()
        self.vao_fs = {p: ctx.vertex_array(p, []) for p in (self.prog_bg, self.prog_down,
                                                           self.prog_up, self.prog_comp)}
        self._make_targets()

    # ------------------------------------------------------------------ set-up
    def _make_stars(self):
        n = int(9000 * self.cfg.star_density)
        r = self.rng
        v = r.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        size = 1.0 + r.random(n) ** 7 * 4.0
        bright = 0.12 + r.random(n) ** 3 * 1.1
        attr = np.stack([size, bright, r.random(n), r.random(n)], axis=1)
        buf = self.ctx.buffer(np.concatenate([v, attr], axis=1).astype("f4").tobytes())
        self.n_stars = n
        self.vao_star = self.ctx.vertex_array(self.prog_star, [(buf, "3f 4f", "in_dir", "in_attr")])

    def _make_dust(self):
        n = self.cfg.dust_count
        r = self.rng
        base = r.uniform(-1, 1, (n, 3))
        attr = np.stack([0.5 + r.random(n) * 1.1, 0.10 + r.random(n) ** 2 * 0.55,
                         r.random(n), 0.05 + r.random(n) * 0.25], axis=1)
        buf = self.ctx.buffer(np.concatenate([base, attr], axis=1).astype("f4").tobytes())
        self.n_dust = n
        self.vao_dust = self.ctx.vertex_array(self.prog_dust, [(buf, "3f 4f", "in_base", "in_attr")])

    def _make_targets(self):
        ctx, (w, h) = self.ctx, self.size
        samples = self.cfg.msaa if self.cfg.msaa > 1 else 0
        self.scene = ctx.texture((w, h), 4, dtype="f2")
        self.scene.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.scene.repeat_x = self.scene.repeat_y = False
        self.fbo_scene = ctx.framebuffer([self.scene])
        if samples:
            try:
                col = ctx.renderbuffer((w, h), 4, samples=samples, dtype="f2")
                dep = ctx.depth_renderbuffer((w, h), samples=samples)
                self.fbo_ms = ctx.framebuffer([col], dep)
            except Exception as exc:                      # driver without MSAA float support
                print(f"[renderer] MSAA unavailable ({exc}); falling back to no MSAA")
                samples = 0
        if not samples:
            dep = ctx.depth_renderbuffer((w, h))
            self.fbo_scene = ctx.framebuffer([self.scene], dep)
            self.fbo_ms = None

        self.bloom_tex, self.bloom_fbo, self.bloom_sizes = [], [], []
        bw, bh = max(w // 2, 2), max(h // 2, 2)
        for _ in range(5):
            t = ctx.texture((bw, bh), 4, dtype="f2")
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            self.bloom_tex.append(t)
            self.bloom_fbo.append(ctx.framebuffer([t]))
            self.bloom_sizes.append((bw, bh))
            bw, bh = max(bw // 2, 2), max(bh // 2, 2)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _set(prog, name, value):
        if name in prog:
            u = prog[name]
            if isinstance(value, (bytes, bytearray)):
                u.write(value)
            else:
                u.value = value

    def _fullscreen(self, prog):
        self.vao_fs[prog].render(moderngl.TRIANGLES, vertices=3)

    # -------------------------------------------------------------------- frame
    def render(self, st, target: moderngl.Framebuffer, out_fade: float = 1.0):
        ctx, cfg, cam = self.ctx, self.cfg, self.camera
        w, h = self.size
        cam.update(st.azimuth, st.elevation, st.distance, st.target)
        view, proj = gl(cam.view), gl(cam.proj)
        S_ = self._set

        scene = self.fbo_ms if self.fbo_ms is not None else self.fbo_scene
        scene.use()
        scene.viewport = (0, 0, w, h)
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        scene.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        # 1 --- background nebula
        S_(self.prog_bg, "u_cam", cam.rot_bytes)
        S_(self.prog_bg, "u_res", (float(w), float(h)))
        S_(self.prog_bg, "u_tan", math.tan(math.radians(cam.fov) / 2))
        S_(self.prog_bg, "u_time", st.time)
        S_(self.prog_bg, "u_fade", st.fade)
        self._fullscreen(self.prog_bg)

        # 2 --- stars (additive)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        S_(self.prog_star, "u_viewrot", gl(cam.view_rot_only))
        S_(self.prog_star, "u_proj", proj)
        S_(self.prog_star, "u_time", st.time)
        S_(self.prog_star, "u_px", self.px)
        S_(self.prog_star, "u_fade", st.fade)
        self.vao_star.render(moderngl.POINTS, vertices=self.n_stars)

        # 3 --- voxel cubes (opaque, depth tested)
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        p = self.prog_cube
        pitch = self._pitch
        S_(p, "u_view", view); S_(p, "u_proj", proj)
        S_(p, "u_time", st.form_time)
        S_(p, "u_swirl", cfg.swirl)
        S_(p, "u_voxel", pitch * cfg.voxel_size)
        S_(p, "u_spark", pitch * cfg.particle_size * 1.6)
        S_(p, "u_selfglow", cfg.self_glow)
        S_(p, "u_edge", st.edge)
        S_(p, "u_wave_y", st.wave_y)
        S_(p, "u_wave_w", 0.9)
        self.vao_cube.render(moderngl.TRIANGLES, instances=self.n)
        ctx.disable(moderngl.CULL_FACE)

        # 4 --- trails + dust: additive, depth-tested against voxels but not written
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        scene.depth_mask = False
        t = self.prog_trail
        S_(t, "u_view", view); S_(t, "u_proj", proj)
        S_(t, "u_time", st.form_time); S_(t, "u_swirl", cfg.swirl)
        S_(t, "u_trail", cfg.trail_length)
        S_(t, "u_gain", 0.30 * cfg.glow_intensity)
        self.vao_trail.render(moderngl.LINES, vertices=2, instances=self.n)

        d = self.prog_dust
        hx, hy, hz = (float(v) for v in self.half_extent)
        S_(d, "u_view", view); S_(d, "u_proj", proj)
        S_(d, "u_time", st.time); S_(d, "u_px", self.px); S_(d, "u_fade", st.fade)
        S_(d, "u_focus", st.distance)
        S_(d, "u_box", (hx * 1.9 + 2.0, hy * 1.25 + 1.0, max(hx, hz) * 1.6 + 2.0))
        self.vao_dust.render(moderngl.POINTS, vertices=self.n_dust)
        scene.depth_mask = True
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)

        # 5 --- resolve MSAA
        if self.fbo_ms is not None:
            ctx.copy_framebuffer(self.fbo_scene, self.fbo_ms)

        # 6 --- bloom
        self._bloom()

        # 7 --- composite
        target.use()
        target.viewport = (0, 0, w, h)
        self.scene.use(0)
        self.bloom_tex[0].use(1)
        c = self.prog_comp
        S_(c, "u_scene", 0); S_(c, "u_bloom", 1)
        S_(c, "u_res", (float(w), float(h)))
        S_(c, "u_bloom_strength", 0.55 * st.glow)
        S_(c, "u_aberration", 0.012)
        S_(c, "u_grain", cfg.film_grain)
        S_(c, "u_time", st.time)
        S_(c, "u_fade", out_fade)
        self._fullscreen(c)

    @property
    def _pitch(self):
        return self.voxel_pitch if self.voxel_pitch else 0.05

    def _bloom(self):
        ctx = self.ctx
        S_ = self._set
        ctx.disable(moderngl.BLEND)
        src = self.scene
        src_size = self.size
        for i, (tex, fbo, sz) in enumerate(zip(self.bloom_tex, self.bloom_fbo, self.bloom_sizes)):
            fbo.use()
            fbo.viewport = (0, 0, *sz)
            src.use(0)
            S_(self.prog_down, "u_src", 0)
            S_(self.prog_down, "u_texel", (1.0 / src_size[0], 1.0 / src_size[1]))
            S_(self.prog_down, "u_threshold", self.cfg.bloom_threshold)
            S_(self.prog_down, "u_prefilter", 1.0 if i == 0 else 0.0)
            self._fullscreen(self.prog_down)
            src, src_size = tex, sz
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for i in range(len(self.bloom_tex) - 1, 0, -1):
            self.bloom_fbo[i - 1].use()
            self.bloom_fbo[i - 1].viewport = (0, 0, *self.bloom_sizes[i - 1])
            self.bloom_tex[i].use(0)
            S_(self.prog_up, "u_src", 0)
            sz = self.bloom_sizes[i]
            S_(self.prog_up, "u_texel", (1.0 / sz[0], 1.0 / sz[1]))
            self._fullscreen(self.prog_up)
        ctx.disable(moderngl.BLEND)
