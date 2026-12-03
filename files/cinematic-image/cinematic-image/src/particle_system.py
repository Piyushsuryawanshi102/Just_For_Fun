"""
Particle system set-up (NumPy side).

All motion is evaluated analytically on the GPU from per-particle constants,
so the CPU only builds ONE static instance buffer:

    target(3) start(3) color(3) params(4 = delay, fall_duration, seed, brightness)

The physics model: each particle free-falls from a start point high above the
structure under constant gravity (fall time = sqrt(2 d / g)), spirals inward
toward the centre column and eases into its voxel slot. Release order is
bottom-up (like a structure being poured into a mould) with a little jitter.
"""
import numpy as np


class ParticleSystem:
    def __init__(self, voxels, cfg, formation_time: float):
        rng = np.random.default_rng(cfg.seed)
        n = voxels.count
        tgt = voxels.positions
        hx, hy, hz = (float(v) for v in voxels.half_extent)
        height = 2 * hy

        # ---- start positions: a wide curtain above the structure converging inward
        start = np.empty_like(tgt)
        start[:, 0] = tgt[:, 0] * cfg.shower_spread + rng.normal(0, 0.04 * hx + 0.3, n)
        start[:, 2] = tgt[:, 2] * 1.0 + rng.normal(0, 0.35 * hx + 0.5, n)
        start[:, 1] = hy + 0.45 * height + (rng.random(n) ** 1.4) * 0.9 * height

        # ---- physics based fall time
        g = max(cfg.gravity, 0.1)
        dist = start[:, 1] - tgt[:, 1]
        fall = np.sqrt(2.0 * dist / g) / max(cfg.falling_speed, 0.05)
        fall *= min(1.0, 0.6 * formation_time / fall.max())      # always leave room to stagger
        fall = np.maximum(fall, 0.25)

        # ---- release order: bottom first, with jitter
        ynorm = (tgt[:, 1] - tgt[:, 1].min()) / max(float(np.ptp(tgt[:, 1])), 1e-6)
        order = ynorm * 0.90 + rng.random(n) * 0.10
        order = (order - order.min()) / max(float(np.ptp(order)), 1e-6)
        delay = order * np.maximum(formation_time - fall, 0.0)

        seed = rng.random(n)
        bright = 0.6 + 2.4 * rng.random(n) ** 2

        self.count = n
        self.land_time = float((delay + fall).max())
        self.instances = np.concatenate([
            tgt, start, voxels.colors,
            np.stack([delay, fall, seed, bright], axis=1),
        ], axis=1).astype("f4")
        assert self.instances.shape == (n, 13)

    def tobytes(self) -> bytes:
        return np.ascontiguousarray(self.instances).tobytes()
