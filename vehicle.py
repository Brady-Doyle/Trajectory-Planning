"""Vehicle geometry. World poses are [rear axle x, rear axle y, heading rad]."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Vehicle:
    width: float = 1.0
    wheelbase: float = 1.7
    rear_overhang: float = 0.35
    front_overhang: float = 0.35
    max_steer_deg: float = 30.0

    def __post_init__(self):
        dims = np.array([self.width, self.wheelbase, self.rear_overhang, self.front_overhang])
        if not np.isfinite(dims).all() or self.width <= 0 or self.wheelbase <= 0 or min(self.rear_overhang, self.front_overhang) < 0:
            raise ValueError('Invalid vehicle dimensions')
        if not 0 < self.max_steer_deg < 90:
            raise ValueError('Steering limit must be between 0 and 90 degrees')

    @property
    def length(self):
        return self.rear_overhang + self.wheelbase + self.front_overhang

    def to_world(self, points, pose):
        """Transform local vehicle coordinates into world coordinates."""
        x, y, theta = np.asarray(pose, dtype=float)
        c, s = np.cos(theta), np.sin(theta)
        return np.asarray(points) @ np.array([[c, s], [-s, c]]) + [x, y]

    def corners(self, pose):
        """Body footprint, in world coordinates (4 x 2)."""
        a = -self.rear_overhang
        b = self.wheelbase + self.front_overhang
        w = self.width / 2
        return self.to_world([[a,-w],[b,-w],[b,w],[a,w]], pose)

    def heading_line(self, pose):
        return self.to_world([[0,0],[self.wheelbase,0]], pose)

    @property
    def max_steer(self):
        """Steering limit in radians."""
        return np.deg2rad(self.max_steer_deg)

    @property
    def min_turn_radius(self):
        """Minimum rear-axle turning radius in metres."""
        return self.wheelbase / np.tan(self.max_steer)

    @property
    def footprint_radius(self):
        """Maximum distance from the rear axle to any body point."""
        return np.hypot(max(self.rear_overhang, self.wheelbase + self.front_overhang), self.width / 2)
