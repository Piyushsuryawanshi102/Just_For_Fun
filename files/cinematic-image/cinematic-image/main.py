#!/usr/bin/env python3
"""
Cinematic Image -> 3D ASCII Pixel-Snow / Voxel Formation Animation.

    python main.py                                           # portrait/image in 3D ASCII snow
    python main.py --image photo.jpg --export out.mp4        # export MP4 video
    python main.py --demo tree --export tree.mp4             # 3D ASCII Christmas tree
    python main.py --image photo.jpg --snapshot 2 6 12       # headless PNG stills
    python main.py --image logo.png --renderer voxel         # legacy OpenGL voxel mode

Interactive keys:  SPACE pause   R restart   S screenshot   F11 fullscreen   ESC quit
"""
import argparse
import dataclasses
import os
import shutil
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler

import numpy as np

from config import Config
from src.animation import Animation
from src.camera import Camera


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = (
            "Cinematic Image is a command-line animation generator. "
            "Run `python main.py --help` for usage."
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def hex_to_rgb(s):
    s = s.lstrip("#")
    if len(s) != 6:
        raise argparse.ArgumentTypeError("colour must be #RRGGBB")
    return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def parse_args(argv=None):
    d = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--renderer", choices=["ascii", "voxel"], default=d.renderer,
                   help="ascii (3D pixel-snow ASCII art) or voxel (legacy OpenGL)")
    p.add_argument("--demo", choices=["", "tree"], default=d.demo,
                   help="built-in 3D scene demo (e.g. 'tree')")
    p.add_argument("--image", default=d.image_path, help="PNG / JPG / JPEG file")

    # ASCII / pixel-snow controls
    p.add_argument("--font-size", type=int, default=d.font_size, help="ASCII font size in px (0=auto)")
    p.add_argument("--cols", type=int, default=d.ascii_cols, help="ASCII grid columns (0=auto)")
    p.add_argument("--snow", type=float, default=d.snow_density, help="falling pixel snow density")
    p.add_argument("--snow-speed", type=float, default=d.snow_speed, help="falling snow speed multiplier")
    p.add_argument("--soft-edge", type=float, default=d.soft_edge, help="feather photo borders into snow (0=off)")
    p.add_argument("--edge-boost", type=float, default=d.edge_boost, help="contour edge glyph crispness (0-1)")
    p.add_argument("--bloom", type=float, default=d.bloom_strength, help="ASCII glow halo intensity")
    p.add_argument("--shimmer", type=float, default=d.shimmer, help="highlight twinkle intensity")
    p.add_argument("--orbit", choices=["auto", "sway", "spin"], default=d.orbit_mode,
                   help="camera orbit style (auto: sway for images, spin for tree)")
    p.add_argument("--message", default=d.message, help="bottom typewriter message")
    p.add_argument("--label", default=d.label, help="bottom-left HUD watermark label")
    p.add_argument("--no-hud", action="store_true", help="hide t / rotation / letters overlay")

    # Shared / legacy voxel controls
    p.add_argument("--particles", type=int, default=d.num_particles, help="approx. voxels (voxel mode)")
    p.add_argument("--particle-size", type=float, default=d.particle_size, help="in-flight spark size")
    p.add_argument("--voxel-size", type=float, default=d.voxel_size, help="cube size vs pitch")
    p.add_argument("--depth", type=float, default=d.image_depth, help="3D relief thickness")
    p.add_argument("--duration", type=float, default=d.duration, help="nominal total seconds")
    p.add_argument("--formation-speed", type=float, default=d.formation_speed)
    p.add_argument("--falling-speed", type=float, default=d.falling_speed)
    p.add_argument("--gravity", type=float, default=d.gravity)
    p.add_argument("--glow", type=float, default=d.glow_intensity, help="glow intensity")
    p.add_argument("--stars", type=float, default=d.star_density, help="star density (voxel mode)")
    p.add_argument("--rotation-speed", type=float, default=d.camera_rotation_speed, help="deg/s")
    p.add_argument("--zoom", type=float, default=d.camera_zoom)
    p.add_argument("--resolution", type=int, nargs=2, default=None, metavar=("W", "H"))
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--color-mode", choices=["original", "mono", "duotone"], default=d.color_mode)
    p.add_argument("--tint", type=hex_to_rgb, default=d.tint, help="#RRGGBB for mono/duotone")
    p.add_argument("--tint2", type=hex_to_rgb, default=d.tint2, help="#RRGGBB second duotone colour")
    p.add_argument("--remove-bg", type=float, default=d.remove_bg, help="flood-fill bg removal tolerance (0=off)")
    p.add_argument("--drop-dark", type=float, default=d.drop_dark, help="drop pixels darker than 0-1")
    p.add_argument("--no-back", action="store_true", help="skip back depth shell")
    p.add_argument("--msaa", type=int, default=d.msaa)
    p.add_argument("--loop", action="store_true")
    p.add_argument("--no-vsync", action="store_true")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--snapshot", type=float, nargs="+", metavar="T", help="render stills at these times (headless)")
    p.add_argument("--export", metavar="FILE.mp4", help="render the whole animation to a video (headless)")
    p.add_argument("--fps", type=int, default=30, help="export frame rate")
    p.add_argument("--out", default="renders", help="output dir for --snapshot")
    return p.parse_args(argv)


def _auto_resolution(cfg: Config) -> tuple:
    if cfg.demo == "tree":
        return (720, 960)
    try:
        from PIL import Image, ImageOps
        with Image.open(cfg.image_path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
        if w > h * 1.15:
            return (1280, 720)
    except Exception:
        pass
    return (720, 960)


def build_config(a) -> Config:
    d = Config()
    cfg = dataclasses.replace(
        d,
        renderer=a.renderer, demo=a.demo, image_path=a.image,
        font_size=a.font_size, ascii_cols=a.cols, snow_density=a.snow,
        snow_speed=a.snow_speed, soft_edge=a.soft_edge, edge_boost=a.edge_boost,
        bloom_strength=a.bloom, shimmer=a.shimmer, orbit_mode=a.orbit,
        message=a.message, label=a.label, show_hud=not a.no_hud,
        num_particles=a.particles, particle_size=a.particle_size,
        voxel_size=a.voxel_size, image_depth=a.depth, duration=a.duration,
        formation_speed=a.formation_speed, falling_speed=a.falling_speed,
        gravity=a.gravity, glow_intensity=a.glow, star_density=a.stars,
        camera_rotation_speed=a.rotation_speed, camera_zoom=a.zoom,
        fullscreen=a.fullscreen, color_mode=a.color_mode, tint=a.tint,
        tint2=a.tint2, remove_bg=a.remove_bg, drop_dark=a.drop_dark,
        solid_back=not a.no_back, msaa=a.msaa, loop=a.loop,
        vsync=not a.no_vsync, seed=a.seed,
    )
    res = tuple(a.resolution) if a.resolution is not None else _auto_resolution(cfg)
    return dataclasses.replace(cfg, resolution=res)


# ----------------------------------------------------------------- ascii pipeline
def build_ascii_scene(cfg: Config):
    from src.ascii_renderer import AsciiRenderer, choose_font_px, GlyphAtlas
    from src.ascii_scene import GLYPHS, build_image_cloud, build_tree_cloud

    t0 = time.time()
    size = tuple(cfg.resolution)
    probe = GlyphAtlas(GLYPHS, choose_font_px(cfg, size))
    cols = max(20, size[0] // probe.cw)
    rows = max(16, size[1] // probe.ch)

    if cfg.demo == "tree":
        cloud = build_tree_cloud(cfg)
        src_name = "demo:tree"
    else:
        cloud = build_image_cloud(cfg, cols, rows, probe.cw, probe.ch)
        src_name = cfg.image_path

    cam = Camera(size[0] / max(size[1], 1), cfg.camera_fov)
    anim = Animation(cfg, cloud.half_extent, cam.fit_distance(cloud.half_extent), is_360=cloud.is_360)
    renderer = AsciiRenderer(cfg, cloud, size)
    print(f"[ascii]    {src_name}: grid {renderer.cols}x{renderer.rows} "
          f"({renderer.cw}x{renderer.ch}px) -> {cloud.count:,} points ({time.time() - t0:.2f}s)")
    print(f"[timeline] build {anim.t_form0:.1f}s -> {anim.t_form1:.1f}s, reveal until "
          f"{anim.t_reveal1:.1f}s, total {anim.total:.1f}s ({anim.orbit_mode})")
    return renderer, anim


def _find_ffmpeg():
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def run_ascii_offscreen(cfg: Config, args):
    from PIL import Image
    import cv2

    size = tuple(cfg.resolution)
    renderer, anim = build_ascii_scene(cfg)

    if args.snapshot:
        os.makedirs(args.out, exist_ok=True)
        for t in args.snapshot:
            st = anim.state(t)
            frame = renderer.render_frame(st)
            path = os.path.join(args.out, f"frame_{t:06.2f}s.png")
            Image.fromarray(frame).save(path)
            print(f"[snapshot] t={t:.2f}s ({st.stage_name}) -> {path}")
        return

    out_path = args.export
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    n = int(round(anim.total * args.fps))
    ff = _find_ffmpeg()
    proc = None
    writer = None

    if ff:
        proc = subprocess.Popen(
            [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(args.fps), "-i", "-",
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", out_path],
            stdin=subprocess.PIPE,
        )
    else:
        ew, eh = size[0] - (size[0] % 2), size[1] - (size[1] % 2)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (ew, eh))
        if not writer.isOpened():
            writer = None
            os.makedirs(out_path + "_frames", exist_ok=True)

    for i in range(n):
        t = i / args.fps
        fade_out = 1.0 - max(0.0, (t - (anim.total - 1.0)))
        frame = renderer.render_frame(anim.state(t), out_fade=max(fade_out, 0.0))
        if proc:
            proc.stdin.write(frame.tobytes())
        elif writer is not None:
            f_bgr = cv2.cvtColor(frame[:eh, :ew], cv2.COLOR_RGB2BGR)
            writer.write(f_bgr)
        else:
            Image.fromarray(frame).save(f"{out_path}_frames/{i:05d}.png")
        if i % 15 == 0:
            print(f"[export]   {i}/{n} ({100.0 * i / max(n, 1):.0f}%)", end="\r", flush=True)

    if proc:
        proc.stdin.close()
        proc.wait()
    elif writer is not None:
        writer.release()
    print(f"\n[export]   done -> {out_path}")


def run_ascii_realtime(cfg: Config):
    try:
        import pygame
    except ImportError:
        _run_ascii_cv2(cfg)
        return

    pygame.init()
    flags = pygame.FULLSCREEN if cfg.fullscreen else 0
    screen = pygame.display.set_mode(cfg.resolution, flags)
    size = screen.get_size()
    cfg = dataclasses.replace(cfg, resolution=size)
    pygame.display.set_caption("ASCII Pixel-Snow 3D")
    renderer, anim = build_ascii_scene(cfg)

    clock = pygame.time.Clock()
    t, paused, running, last_stage, shot = 0.0, False, True, 0, 0
    while running:
        dt = clock.tick(cfg.fps_cap) / 1000.0
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                elif e.key == pygame.K_s:
                    from PIL import Image
                    frame = renderer.render_frame(anim.state(t))
                    Image.fromarray(frame).save(f"screenshot_{shot:03d}.png")
                    print(f"[screenshot] screenshot_{shot:03d}.png")
                    shot += 1
        if not paused:
            t += min(dt, 0.05)
            if cfg.loop and t > anim.total:
                t = 0.0
        st = anim.state(t)
        if st.stage != last_stage:
            print(f"[stage {st.stage}] {st.stage_name}  (t={t:.1f}s)")
            last_stage = st.stage
        frame = renderer.render_frame(st)
        surf = pygame.image.frombuffer(frame.tobytes(), size, "RGB")
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        if int(t * 4) % 4 == 0:
            pygame.display.set_caption(f"ASCII Pixel-Snow  |  {clock.get_fps():.0f} fps  |  {st.stage_name}")
    pygame.quit()


def _run_ascii_cv2(cfg: Config):
    import cv2
    from PIL import Image

    win = "ASCII Pixel-Snow 3D  (SPACE pause | R restart | S shot | ESC quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    w, h = cfg.resolution
    cv2.resizeWindow(win, w, h)
    if cfg.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    renderer, anim = build_ascii_scene(cfg)
    t, paused, last_stage, shot = 0.0, False, 0, 0
    prev = time.perf_counter()
    wait_ms = max(1, int(round(1000.0 / max(cfg.fps_cap, 1))))

    while True:
        now = time.perf_counter()
        dt = now - prev
        prev = now
        if not paused:
            t += min(dt, 0.05)
            if cfg.loop and t > anim.total:
                t = 0.0
        st = anim.state(t)
        if st.stage != last_stage:
            print(f"[stage {st.stage}] {st.stage_name}  (t={t:.1f}s)")
            last_stage = st.stage

        frame = renderer.render_frame(st)
        cv2.imshow(win, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("r"), ord("R")):
            t = 0.0
        elif key in (ord("s"), ord("S")):
            Image.fromarray(frame).save(f"screenshot_{shot:03d}.png")
            print(f"[screenshot] screenshot_{shot:03d}.png")
            shot += 1

        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break

    cv2.destroyAllWindows()


# ----------------------------------------------------------------- voxel legacy
def build_voxel_scene(cfg, ctx, size):
    from src.image_processor import process_image
    from src.particle_system import ParticleSystem
    from src.renderer import Renderer

    t0 = time.time()
    voxels = process_image(cfg)
    cols, rows, layers = voxels.grid
    print(f"[image]    {cfg.image_path}: grid {cols}x{rows}x{layers} -> {voxels.count:,} voxels "
          f"({time.time() - t0:.2f}s)")
    cam = Camera(size[0] / size[1], cfg.camera_fov)
    anim = Animation(cfg, voxels.half_extent, cam.fit_distance(voxels.half_extent))
    particles = ParticleSystem(voxels, cfg, anim.formation_time)
    renderer = Renderer(ctx, cfg, particles, size, voxels.half_extent)
    renderer.voxel_pitch = voxels.pitch
    print(f"[timeline] build {anim.t_form0:.1f}s -> {anim.t_form1:.1f}s, reveal until "
          f"{anim.t_reveal1:.1f}s, total {anim.total:.1f}s")
    return renderer, anim


def make_offscreen(size):
    import moderngl
    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception:
        ctx = moderngl.create_standalone_context()
    tex = ctx.texture(size, 3)
    return ctx, ctx.framebuffer([tex])


def read_frame(fbo, size):
    raw = fbo.read(components=3)
    return np.flipud(np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3))


def run_voxel_offscreen(cfg, args):
    from PIL import Image
    size = tuple(cfg.resolution)
    ctx, fbo = make_offscreen(size)
    print(f"[gl]       {ctx.info['GL_RENDERER']}")
    renderer, anim = build_voxel_scene(cfg, ctx, size)

    if args.snapshot:
        os.makedirs(args.out, exist_ok=True)
        for t in args.snapshot:
            renderer.render(anim.state(t), fbo)
            path = os.path.join(args.out, f"frame_{t:06.2f}s.png")
            Image.fromarray(read_frame(fbo, size)).save(path)
            print(f"[snapshot] t={t:.2f}s ({anim.state(t).stage_name}) -> {path}")
        return

    n = int(anim.total * args.fps)
    ff = _find_ffmpeg()
    proc = None
    if ff:
        proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{size[0]}x{size[1]}", "-r", str(args.fps), "-i", "-",
                                 "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", args.export],
                                stdin=subprocess.PIPE)
    else:
        os.makedirs(args.export + "_frames", exist_ok=True)
    for i in range(n):
        t = i / args.fps
        fade_out = 1.0 - max(0.0, (t - (anim.total - 1.0)))
        renderer.render(anim.state(t), fbo, out_fade=max(fade_out, 0.0))
        frame = read_frame(fbo, size)
        if proc:
            proc.stdin.write(frame.tobytes())
        else:
            Image.fromarray(frame).save(f"{args.export}_frames/{i:05d}.png")
        if i % 30 == 0:
            print(f"[export]   {i}/{n}", end="\r", flush=True)
    if proc:
        proc.stdin.close()
        proc.wait()
    print(f"\n[export]   done -> {args.export}")


def run_voxel_realtime(cfg):
    import moderngl
    import pygame
    pygame.display.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.FULLSCREEN if cfg.fullscreen else 0)
    screen = pygame.display.set_mode(cfg.resolution, flags, vsync=1 if cfg.vsync else 0)
    size = screen.get_size()
    pygame.display.set_caption("Cinematic Image")
    ctx = moderngl.create_context()
    print(f"[gl]       {ctx.info['GL_RENDERER']}")
    renderer, anim = build_voxel_scene(cfg, ctx, size)

    clock = pygame.time.Clock()
    t, paused, running, last_stage, shot = 0.0, False, True, 0, 0
    while running:
        dt = clock.tick(cfg.fps_cap) / 1000.0
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                elif e.key == pygame.K_s:
                    from PIL import Image
                    raw = ctx.screen.read(components=3)
                    img = np.flipud(np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3))
                    Image.fromarray(img).save(f"screenshot_{shot:03d}.png")
                    print(f"[screenshot] screenshot_{shot:03d}.png")
                    shot += 1
        if not paused:
            t += min(dt, 0.05)
            if cfg.loop and t > anim.total:
                t = 0.0
        st = anim.state(t)
        if st.stage != last_stage:
            print(f"[stage {st.stage}] {st.stage_name}  (t={t:.1f}s)")
            last_stage = st.stage
        renderer.render(st, ctx.screen)
        pygame.display.flip()
        if int(t * 4) % 4 == 0:
            pygame.display.set_caption(f"Cinematic Image  |  {clock.get_fps():.0f} fps  |  {st.stage_name}")
    pygame.quit()


def main(argv=None):
    args = parse_args(argv)
    cfg = build_config(args)
    if not cfg.demo and not os.path.isfile(cfg.image_path):
        sys.exit(f"Image not found: {cfg.image_path}")

    if cfg.renderer == "ascii":
        if args.snapshot or args.export:
            run_ascii_offscreen(cfg, args)
        else:
            run_ascii_realtime(cfg)
    else:
        if args.snapshot or args.export:
            run_voxel_offscreen(cfg, args)
        else:
            run_voxel_realtime(cfg)


if __name__ == "__main__":
    main()
