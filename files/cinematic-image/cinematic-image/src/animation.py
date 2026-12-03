"""
Animation timeline: maps wall-clock time to a FrameState (camera, glow, fades).

Stages
  1  Dark pixel-snow intro      (falling snow + stars, camera drifting)
  2  Particle shower            (first third of the build)
  3  Image / structure build    (bottom-up luminous crystallization)
  4  3D structure reveal        (camera orbit, shimmer wave, glow pulse)
  5  Final cinematic reveal     (orbit continues, hold)
"""
import math
from dataclasses import dataclass


def smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0) if b != a else 1.0
    return t * t * (3 - 2 * t)


@dataclass
class FrameState:
    time: float
    form_time: float       # clock for formation (0 = build starts)
    formation_time: float  # total duration of formation phase
    t_form1: float         # wall-clock time when formation finishes
    azimuth: float
    elevation: float
    distance: float
    target: tuple
    glow: float
    fade: float
    edge: float
    wave_y: float
    rotation_deg: float
    stage: int
    stage_name: str


STAGES = {
    1: "Dark cinematic environment",
    2: "Particle shower",
    3: "Image formation",
    4: "3D voxel structure",
    5: "Final cinematic reveal",
}


class Animation:
    def __init__(self, cfg, half_extent, fit_distance, is_360: bool = True):
        self.cfg = cfg
        self.hy = float(half_extent[1])
        self.fit = fit_distance / max(cfg.camera_zoom, 0.1)
        base = max(2.0, cfg.duration - cfg.intro_time - cfg.reveal_time - cfg.hold_time)
        self.formation_time = base / max(cfg.formation_speed, 0.05)
        self.t_form0 = cfg.intro_time
        self.t_form1 = self.t_form0 + self.formation_time
        self.t_reveal1 = self.t_form1 + cfg.reveal_time
        self.total = self.t_reveal1 + cfg.hold_time
        self.ramp = 2.5

        mode = getattr(cfg, "orbit_mode", "auto")
        if mode == "auto":
            self.orbit_mode = "spin" if is_360 else "sway"
        else:
            self.orbit_mode = mode
        self.orbit_start = 0.0 if cfg.renderer == "ascii" else (self.t_form1 - 1.5)

    def _orbit_angle(self, t: float) -> float:
        """Integral of a smoothstep-ramped angular velocity (radians)."""
        w = math.radians(self.cfg.camera_rotation_speed)
        if self.orbit_mode == "sway":
            # Smooth 3D pendulum sweep around front view (±28 deg)
            amp = math.radians(28.0)
            freq = max(w / max(amp, 1e-4), 0.25) * 0.65
            ramp = smoothstep(0.0, self.t_form1 * 0.45, t)
            return amp * math.sin(t * freq - 0.55) * ramp

        x = t - self.orbit_start
        if x <= 0:
            return 0.0
        s = min(x / self.ramp, 1.0)
        if s < 1.0:
            return w * self.ramp * (s ** 3 - s ** 4 / 2)
        return w * (self.ramp * 0.5 + (x - self.ramp))

    def state(self, t: float) -> FrameState:
        c = self.cfg
        ft = t - self.t_form0
        k = smoothstep(0.0, self.t_reveal1, t)
        if c.renderer == "ascii":
            dist = self.fit * (1.14 - 0.14 * k)
            elev = math.radians(3.0 + 4.5 * k + 2.0 * math.sin(0.35 * t))
            if self.orbit_mode == "spin":
                az = math.radians(176.0) + self._orbit_angle(t)
            else:
                az = self._orbit_angle(t)
        else:
            dist = self.fit * (1.50 - 0.45 * k)
            elev = math.radians(5.0 + 6.0 * k + 2.5 * math.sin(0.33 * t))
            sway_fade = 1.0 - smoothstep(self.orbit_start, self.orbit_start + self.ramp, t)
            az = (math.radians(-24.0)
                  + math.radians(15.0) * math.sin(0.38 * t) * sway_fade
                  + self._orbit_angle(t))

        ty = (1.0 - smoothstep(0.0, self.t_form1, t)) * -0.04 * self.hy

        pulse = math.exp(-(((t - self.t_form1 - 0.5) / 1.2) ** 2))
        glow = c.glow_intensity * (1.0 + 0.7 * pulse)
        fade = smoothstep(0.0, 1.2, t)
        edge = c.edge_glow * smoothstep(self.t_form1 - 1.0, self.t_form1 + 2.5, t)

        w0, w1 = self.t_form1 + 0.2, self.t_form1 + c.reveal_time * 0.9
        wave = -1e3
        if w0 <= t <= w1:
            wave = (-self.hy - 1.0) + (2 * self.hy + 2.0) * smoothstep(w0, w1, t)

        if t < self.t_form0:
            st = 1
        elif ft < self.formation_time * 0.3:
            st = 2
        elif t < self.t_form1:
            st = 3
        elif t < self.t_reveal1:
            st = 4
        else:
            st = 5

        rot_deg = math.degrees(az) % 360.0
        return FrameState(
            t, ft, self.formation_time, self.t_form1,
            az, elev, dist, (0.0, ty, 0.0), glow, fade, edge, wave,
            rot_deg, st, STAGES[st],
        )
