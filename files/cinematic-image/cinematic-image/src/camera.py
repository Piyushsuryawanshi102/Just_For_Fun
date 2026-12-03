"""Orbit camera + matrix math (pure NumPy, column-major upload helpers)."""
import math

import numpy as np


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.asarray(v, np.float32) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def gl(m):
    """Row-major numpy matrix -> column-major bytes for a GLSL uniform."""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


class Camera:
    def __init__(self, aspect, fov_deg=40.0, near=0.1, far=600.0):
        self.aspect, self.fov, self.near, self.far = aspect, fov_deg, near, far
        self.eye = np.array([0, 0, 10], np.float32)
        self.view = np.eye(4, dtype=np.float32)
        self.proj = perspective(fov_deg, aspect, near, far)

    def fit_distance(self, half_extent):
        """Distance at which the structure's front view fills the frame (with margin)."""
        t = math.tan(math.radians(self.fov) / 2)
        hx, hy, hz = (float(v) for v in half_extent)
        return max(hy / t, hx / (t * self.aspect)) * 1.22 + hz

    def update(self, azimuth, elevation, distance, target=(0, 0, 0)):
        target = np.asarray(target, np.float32)
        ce = math.cos(elevation)
        self.eye = target + distance * np.array(
            [math.sin(azimuth) * ce, math.sin(elevation), math.cos(azimuth) * ce], np.float32)
        self.view = look_at(self.eye, target)

    @property
    def view_rot_only(self):
        m = self.view.copy()
        m[:3, 3] = 0
        return m

    @property
    def rot_bytes(self):
        """mat3 camera->world rotation as GLSL bytes (see note: rows of view == columns of cam2world)."""
        return np.ascontiguousarray(self.view[:3, :3], dtype=np.float32).tobytes()
