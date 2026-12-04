"""Kinematic bicycle, rear axle reference; metres and radians. No planner."""
import math
import numpy as np


def wrap_angle(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


def step(pose, distance, steering, vehicle):
    """Exact constant-steering arc. Signed distance permits reverse.

    Steering is in radians, positive left. No lateral slip or dynamics.
    A command beyond the steering limit is rejected, not silently clipped.
    """
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (3,) or not np.isfinite(pose).all() or not np.isfinite([distance, steering]).all():
        raise ValueError('Expected finite pose, distance and steering')
    if abs(steering) > vehicle.max_steer + 1e-12:
        raise ValueError('Steering exceeds vehicle limit')
    x, y, theta = pose
    curvature = math.tan(steering) / vehicle.wheelbase
    delta = distance * curvature
    # sinc form remains stable near zero curvature; np.sinc uses pi units.
    chord = distance * np.sinc(delta / (2 * np.pi))
    return np.array([x + chord * math.cos(theta + delta / 2),
                     y + chord * math.sin(theta + delta / 2),
                     wrap_angle(theta + delta)])


def rollout(pose, distance, steering, vehicle, spacing=0.1):
    """Sample one exact arc for visualization, including both endpoints."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('Spacing must be positive')
    n = max(1, math.ceil(abs(distance) / spacing))
    return np.array([step(pose, d, steering, vehicle) for d in np.linspace(0, distance, n + 1)])
