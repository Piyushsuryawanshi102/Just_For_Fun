"""
Central configuration for the cinematic image -> 3D ASCII / voxel formation animation.

Every value here can be edited directly, or overridden from the command line
(see `python main.py --help`).
"""
from dataclasses import dataclass


@dataclass
class Config:
    # ------------------------------------------------------------------ mode
    renderer: str = "ascii"           # ascii | voxel
    demo: str = ""                    # "" (use image_path) | "tree" (3D ASCII Christmas tree)

    # ------------------------------------------------------------------ input
    image_path: str = "assets/my_image.png"
    max_image_side: int = 2048        # larger inputs are downscaled first

    # ----------------------------------------------------------------- window
    resolution: tuple = (720, 960)    # (width, height); None or 0 auto-orients to image
    fullscreen: bool = False
    vsync: bool = True
    fps_cap: int = 30
    msaa: int = 4                     # 0 / 2 / 4 / 8 samples (voxel renderer only)

    # ------------------------------------------------------------- ascii look
    font_size: int = 0                # 0 = auto (~11-16px scaled by resolution)
    ascii_cols: int = 0               # 0 = auto from resolution & font_size
    snow_density: float = 1.0         # falling pixel snow multiplier
    snow_speed: float = 1.0           # falling snow speed multiplier
    soft_edge: float = 0.14           # 0..0.35: dissolves rectangular photo borders into snow
    edge_boost: float = 0.55          # 0..1: structural edge character crispness (| / - \)
    bloom_strength: float = 0.65      # luminous glow around bright sparks & highlights
    shimmer: float = 1.0              # twinkling highlight intensity
    orbit_mode: str = "auto"          # auto | sway | spin (auto: sway for photos, spin for tree)
    message: str = ""                 # optional typewriter text at bottom (auto for tree demo)
    label: str = ""                   # optional bottom-left watermark label
    show_hud: bool = True             # show t / rotation / letters overlay

    # -------------------------------------------------------------- particles
    num_particles: int = 90000        # approx. total voxel count (voxel mode)
    particle_size: float = 0.55       # size of in-flight sparks (x voxel pitch)
    voxel_size: float = 0.94          # cube size relative to grid pitch (<1 leaves gaps)
    structure_size: float = 10.0      # world size of the structure's longest side
    image_depth: float = 0.22         # thickness as fraction of the longest side
    depth_weights: tuple = (0.40, 0.45, 0.15)  # (luminance, rounded dome, edges)
    solid_back: bool = True           # add a (dimmed) back plate so 3D rotation looks solid
    back_dim: float = 0.45
    alpha_threshold: float = 0.5      # pixels with alpha below this are dropped
    remove_bg: float = 0.0            # >0: flood-fill remove background colour (tolerance 0-255)
    drop_dark: float = 0.0            # >0: drop pixels darker than this (0-1)

    # ------------------------------------------------------------------ colour
    color_mode: str = "original"      # original | mono | duotone
    tint: tuple = (0.35, 0.85, 1.00)  # used by mono / duotone (RGB 0-1)
    tint2: tuple = (1.00, 0.40, 0.78) # second colour for duotone
    saturation: float = 1.18
    brightness: float = 1.05

    # --------------------------------------------------------------- animation
    duration: float = 20.0            # nominal total length in seconds
    intro_time: float = 1.2           # pixel snow intro before formation begins
    reveal_time: float = 4.5          # camera reveal after the last particle lands
    hold_time: float = 4.8            # hold / orbit on the finished structure
    formation_speed: float = 1.0      # >1 compresses the build phase
    falling_speed: float = 1.0        # multiplier on fall speed
    gravity: float = 9.8              # world units / s^2 (voxel mode)
    swirl: float = 0.85               # spiral twist of falling sparks
    shower_spread: float = 1.4        # how much wider than target in-flight sparks start
    trail_length: float = 0.12        # seconds of motion shown as a trail (voxel mode)
    loop: bool = False                # restart after finishing (otherwise orbit continues forever)

    # ------------------------------------------------------------------- look
    glow_intensity: float = 1.0
    bloom_threshold: float = 0.72
    star_density: float = 1.0
    dust_count: int = 1800
    camera_rotation_speed: float = 16.0   # degrees / second during spin / sway
    camera_zoom: float = 1.0
    camera_fov: float = 40.0
    edge_glow: float = 0.9
    self_glow: float = 0.10
    film_grain: float = 0.010
    seed: int = 7


DEFAULT = Config()
