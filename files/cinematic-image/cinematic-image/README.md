# Cinematic Image → 3D ASCII Pixel-Snow Animation

Turns any PNG / JPG / JPEG (or the built-in 3D Christmas Tree scene) into a crisp
monospaced **3D ASCII & pixel-snow** cinematic animation: layered falling ASCII snow,
luminous bottom-up particle crystallization, twinkling highlights, HDR bloom halo,
and smooth 3D camera orbit.

```bash
pip install -r requirements.txt
python main.py                                           # preview assets/my_image.png
python main.py --image assets/my_image.png --export out.mp4 --fps 30
python main.py --demo tree --export tree.mp4 --fps 30    # 3D ASCII Christmas tree
```

Keys: `SPACE` pause · `R` restart · `S` screenshot · `ESC` quit

## Web preview

Deploy this project to Vercel to use the browser-based image uploader. The site
accepts PNG/JPEG images up to 3 MB and returns a compact animated GIF preview.
The upload is rendered temporarily by the Python function and is not stored.
The original command-line interface remains available for full-resolution
previews and video exports.

Vercel uses the `api.render:handler` entrypoint configured in `pyproject.toml`.
It serves the page from `public/index.html` and handles the `POST /api/render`
upload request. The command-line interface remains unchanged.

## How it works

| Module | Responsibility |
|---|---|
| `src/ascii_scene.py` | Builds 3D sculpted ASCII point clouds from any image (edge-aware glyphs, soft snow border dissolve, 3D relief & back shell) or the 3D Christmas tree (`--demo tree`). |
| `src/ascii_renderer.py` | Pre-renders a crisp monospace glyph atlas, simulates 3-layer falling pixel snow, runs vectorized Z-buffered 3D projection, and adds a 2-scale HDR bloom halo. |
| `src/animation.py` | Timeline → 3D sway/spin orbit, formation wavefront, shimmer sweep, stage names. |
| `src/camera.py` | Orbit camera + perspective/look-at matrices (pure NumPy). |
| `config.py` | All tunables (also exposed as CLI flags). |
| `src/renderer.py`, `src/shaders.py` | Legacy OpenGL 3D voxel renderer (`--renderer voxel`). |

## Common options

```bash
# Portrait / photo in 9:16 Reels resolution with custom message
python main.py --image assets/my_image.png --resolution 1080 1920 --export reel.mp4 --fps 30

# Crisp 3D ASCII Christmas tree with falling snow & typewriter message
python main.py --demo tree --resolution 1080 1350 --export tree.mp4 --fps 30

# Customize snow, font density, border fade, bloom, and colour mode
python main.py --image photo.jpg --snow 1.5 --font-size 10 --soft-edge 0.18 --bloom 0.8
python main.py --image logo.png --remove-bg 25 --soft-edge 0 --orbit spin
python main.py --image photo.jpg --color-mode duotone --tint "#00e5ff" --tint2 "#ff2d95"
python main.py --image photo.jpg --snapshot 2 6 12 --out renders
```

| Flag | Meaning |
|---|---|
| `--renderer ascii\|voxel` | `ascii` (default 3D pixel-snow ASCII) or `voxel` (OpenGL cubes) |
| `--demo tree` | Built-in 3D Christmas tree with fairy lights, tinsel, baubles, presents & star |
| `--font-size N` / `--cols N` | Monospace glyph size or column count (`0` = auto) |
| `--snow F` / `--snow-speed F` | Falling pixel snow density and speed multiplier |
| `--soft-edge F` | Dissolve rectangular photo borders into falling snow (`0` = hard edge) |
| `--edge-boost F` | Contour edge glyph crispness (`|`, `/`, `-`, `\`) |
| `--bloom F` / `--shimmer F` | Luminous glow halo and highlight twinkle intensity |
| `--orbit auto\|sway\|spin` | `sway` (±28° 3D sweep for photos) or `spin` (continuous 360° orbit) |
| `--message "..."` | Optional bottom typewriter text after formation completes |
| `--no-hud` | Hide `t`, `rotation`, and `letters` overlay |
| `--export FILE.mp4` | Render full animation to MP4 (uses `ffmpeg`, with `OpenCV` fallback) |
| `--snapshot T1 T2 ...` | Render PNG stills at specific timestamps |
