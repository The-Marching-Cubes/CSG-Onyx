"""Orbit camera for the CSG:Onyx viewport.

World is Z-up (the usual convention for CAD / 3D printing).
The camera orbits around `target` at `distance`, with `yaw` measured around +Z
from the +X axis and `pitch` measured up from the XY plane.
"""

import math

Vec3 = tuple[float, float, float]

WORLD_UP: Vec3 = (0.0, 0.0, 1.0)


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(a: Vec3) -> Vec3:
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return (a[0] / n, a[1] / n, a[2] / n)


class OrbitCamera:
    PITCH_LIMIT = math.radians(89.0)
    MIN_DISTANCE = 1e-4
    MAX_DISTANCE = 1e5

    # Default ("home") view
    HOME_TARGET: Vec3 = (0.0, 0.0, 0.0)
    HOME_YAW = math.radians(-60.0)
    HOME_PITCH = math.radians(25.0)
    HOME_DISTANCE = 8.0

    def __init__(self, fov_deg: float = 45.0):
        self.fov = math.radians(fov_deg)
        self.home_target = self.HOME_TARGET
        self.home_distance = self.HOME_DISTANCE
        self.reset()

    def reset(self) -> None:
        self.target = self.home_target
        self.yaw = self.HOME_YAW
        self.pitch = self.HOME_PITCH
        self.distance = self.home_distance

    def set_home(self, center: Vec3, radius: float) -> None:
        """Make the home view fit a bounding sphere (doesn't move the camera)."""
        radius = max(radius, 1e-4)
        self.home_target = tuple(center)
        # distance where a sphere of this radius just fits the vertical fov, plus margin
        self.home_distance = min(radius / math.sin(self.fov / 2) * 1.15, self.MAX_DISTANCE)

    def frame(self, center: Vec3, radius: float) -> None:
        """Zoom to fit a bounding sphere, keeping the current angle."""
        self.set_home(center, radius)
        self.target = self.home_target
        self.distance = self.home_distance

    # ---- derived vectors ------------------------------------------------

    @property
    def tan_half_fov(self) -> float:
        return math.tan(self.fov / 2)

    def basis(self) -> tuple[Vec3, Vec3, Vec3, Vec3]:
        """Return (position, forward, right, up), all unit length except position."""
        cp = math.cos(self.pitch)
        to_eye = (cp * math.cos(self.yaw), cp * math.sin(self.yaw), math.sin(self.pitch))
        position = _add(self.target, _scale(to_eye, self.distance))
        forward = _scale(to_eye, -1.0)
        right = _normalize(_cross(forward, WORLD_UP))
        up = _cross(right, forward)
        return position, forward, right, up

    # ---- interaction ----------------------------------------------------

    def orbit(self, dx_px: float, dy_px: float, sensitivity: float = 0.008) -> None:
        """Rotate around the target. Dragging down raises the camera."""
        self.yaw -= dx_px * sensitivity
        self.pitch += dy_px * sensitivity
        self.pitch = max(-self.PITCH_LIMIT, min(self.PITCH_LIMIT, self.pitch))

    def pan(self, dx_px: float, dy_px: float, viewport_height_px: float) -> None:
        """Move the target so the scene follows the cursor."""
        _, _, right, up = self.basis()
        world_per_px = 2 * self.distance * self.tan_half_fov / max(viewport_height_px, 1.0)
        offset = _add(_scale(right, -dx_px * world_per_px), _scale(up, dy_px * world_per_px))
        self.target = _add(self.target, offset)

    def zoom(self, wheel_delta: float, sensitivity: float = 0.0015) -> None:
        """Positive delta zooms out, negative zooms in (rendercanvas wheel dy convention)."""
        self.distance *= math.exp(wheel_delta * sensitivity)
        self.distance = max(self.MIN_DISTANCE, min(self.MAX_DISTANCE, self.distance))
