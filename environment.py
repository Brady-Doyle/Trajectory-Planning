"""Road geometry and reusable scenarios. Units: metres and radians.
No plotting, vehicle model, collision detection or planning in this file.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RoadPiece:
    length: float
    curvature: float = 0.0  # positive = left, negative = right

    def pose(self, start, s):
        """Return (x, y, heading) at distance s from the piece entrance."""
        x, y, theta = start
        k = self.curvature
        if abs(k) < 1e-12:
            return np.array([x + s * math.cos(theta),
                             y + s * math.sin(theta), theta])
        end_theta = theta + k * s
        return np.array([x + (math.sin(end_theta) - math.sin(theta)) / k,
                         y + (math.cos(theta) - math.cos(end_theta)) / k,
                         end_theta])


def straight(length):
    if length <= 0:
        raise ValueError('Straight length must be positive')
    return RoadPiece(length)


def turn(radius, angle_deg):
    """Circular arc; positive angle = left, negative = right."""
    if radius <= 0 or angle_deg == 0:
        raise ValueError('Use a positive radius and nonzero angle')
    angle = math.radians(angle_deg)
    return RoadPiece(radius * abs(angle), math.copysign(1 / radius, angle))


@dataclass(frozen=True)
class ObstacleSpec:
    """Obstacle relative to a module: s = along road, d = left of road centre.
    For circles, size is (radius,). For boxes, size is (length, width).
    yaw_deg rotates the box relative to the local road heading.
    """
    kind: str
    s: float
    d: float
    size: tuple
    yaw_deg: float = 0.0


def circle(s, d, radius):
    return ObstacleSpec('circle', s, d, (radius,))


def box(s, d, length, width, yaw_deg=0.0):
    return ObstacleSpec('box', s, d, (length, width), yaw_deg)


@dataclass(frozen=True)
class Scenario:
    title: str
    pieces: tuple
    obstacles: tuple = ()

    @property
    def length(self):
        return sum(piece.length for piece in self.pieces)


# Edit these definitions or add your own. Default road width is 6 m.
SCENARIOS = {
    'straight': Scenario('Straight road', (straight(20),)),
    'single': Scenario('Single obstacle', (straight(20),), (
        circle(10, 0, 0.8),)),
    'slalom': Scenario('Slalom', (straight(32),), (
        circle(6, 0.9, 0.85), circle(12, -0.9, 0.85),
        circle(18, 0.9, 0.85), circle(24, -0.9, 0.85))),
    'narrow_gate': Scenario('Narrow gate', (straight(20),), (
        box(10, 2.0, 1.2, 1.9), box(10, -2.0, 1.2, 1.9))),
    'left_turn': Scenario('Left turn', (
        straight(5), turn(12, 60), straight(5))),
    'right_turn': Scenario('Right turn', (
        straight(5), turn(12, -60), straight(5))),
    'u_turn': Scenario('U-turn', (
        straight(8), turn(8, 180), straight(8))),
    's_bend': Scenario('S-bend', (
        straight(4), turn(12, 45), turn(12, -45), straight(4))),
    'curve_obstacle': Scenario('Obstacle on a curve', (
        straight(5), turn(12, 45), straight(5)), (
        box(9.7, 0.15, 2.0, 1.2, 20),)),
    'chicane': Scenario('Offset barriers', (straight(28),), (
        box(8, 1.5, 1.3, 2.8), box(15, -1.5, 1.3, 2.8),
        box(22, 1.5, 1.3, 2.8))),
}

# Every new module continues from the previous module's exit position AND heading.
DEFAULT_TRACK = ('single', 'left_turn', 'slalom', 'right_turn',
                 'narrow_gate', 's_bend', 'curve_obstacle', 'chicane', 'u_turn')


@dataclass(frozen=True)
class Obstacle:
    """World-coordinate obstacle used by future planners and visualization."""
    kind: str
    x: float
    y: float
    theta: float
    size: tuple

    def corners(self):
        """Four world-coordinate vertices of a rectangular obstacle."""
        if self.kind != 'box':
            raise ValueError('Only boxes have corners')
        length, width = self.size
        local = np.array([[-length/2, -width/2], [length/2, -width/2],
                          [length/2, width/2], [-length/2, width/2]])
        c, s = math.cos(self.theta), math.sin(self.theta)
        rotation = np.array([[c, -s], [s, c]])
        return local @ rotation.T + [self.x, self.y]


@dataclass
class Road:
    width: float
    pieces: tuple
    piece_starts: np.ndarray  # starting arc-length for each piece
    piece_poses: np.ndarray   # starting world pose for each piece
    centerline: np.ndarray    # sampled (x, y, heading), not a planned path
    station: np.ndarray       # arc length of each centerline sample
    left_edge: np.ndarray
    right_edge: np.ndarray
    obstacles: list
    modules: list             # (scenario key, start station, end station)
    start: np.ndarray
    goal: np.ndarray
    endpoint_margin: float = 2.5

    @property
    def length(self):
        return self.piece_starts[-1] + self.pieces[-1].length

    @property
    def polygon(self):
        """Road corridor vertices, including entrance/exit end caps."""
        return np.vstack((self.left_edge, self.right_edge[::-1]))

    def pose_at(self, s, d=0.0):
        """Convert road-relative (s,d) to world (x,y,heading)."""
        if s < -1e-8 or s > self.length + 1e-8:
            raise ValueError('Station outside road')
        s = float(np.clip(s, 0, self.length))
        i = min(np.searchsorted(self.piece_starts, s, side='right') - 1,
                len(self.pieces) - 1)
        pose = self.pieces[i].pose(self.piece_poses[i], s - self.piece_starts[i])
        pose[:2] += d * np.array([-math.sin(pose[2]), math.cos(pose[2])])
        return pose


def build_road(names=('straight',), width=6.0, resolution=0.15,
               origin=(0.0, 0.0, 0.0), endpoint_margin=2.5):
    """Connect named scenarios into a road, preserving position and heading.

    The road must not fold back onto itself; global self-intersection checks
    are intentionally deferred. Width is constant along the entire road.
    resolution is maximum spacing of sampled geometry, in metres.
    """
    if isinstance(names, str):
        names = (names,)
    names = tuple(names)
    if not names or width <= 0 or resolution <= 0 or endpoint_margin < 0:
        raise ValueError('Provide scenarios, positive width/resolution and nonnegative margin')
    pieces, starts, poses, modules, pending = [], [], [], [], []
    samples, stations = [], []
    current = np.asarray(origin, dtype=float)
    if current.shape != (3,):
        raise ValueError('Origin must be (x, y, heading in radians)')
    s0 = 0.0
    for name in names:
        if name not in SCENARIOS:
            raise ValueError(f'Unknown scenario: {name}')
        scenario = SCENARIOS[name]
        module_start = s0
        for spec in scenario.obstacles:
            if not 0 <= spec.s <= scenario.length:
                raise ValueError(f'Obstacle outside module: {name}')
            pending.append((module_start + spec.s, spec))
        for piece in scenario.pieces:
            if abs(piece.curvature) * width / 2 >= 1:
                raise ValueError('Turn radius must be greater than half the road width')
            pieces.append(piece)
            starts.append(s0)
            poses.append(current.copy())
            local_s = np.linspace(0, piece.length,
                                  math.ceil(piece.length / resolution) + 1)
            if samples:  # avoid duplicating a shared endpoint
                local_s = local_s[1:]
            for distance in local_s:
                samples.append(piece.pose(current, distance))
                stations.append(s0 + distance)
            current = piece.pose(current, piece.length)
            s0 += piece.length
        modules.append((name, module_start, s0))
    if 2 * endpoint_margin >= s0:
        raise ValueError('Endpoint margins must leave a positive planning distance')
    centerline = np.array(samples)
    normal = np.column_stack((-np.sin(centerline[:, 2]), np.cos(centerline[:, 2])))
    left = centerline[:, :2] + width / 2 * normal
    right = centerline[:, :2] - width / 2 * normal
    road = Road(width, tuple(pieces), np.array(starts), np.array(poses),
                centerline, np.array(stations), left, right, [], modules,
                np.empty(3), np.empty(3), endpoint_margin)
    for station, spec in pending:
        x, y, theta = road.pose_at(station, spec.d)
        road.obstacles.append(Obstacle(spec.kind, x, y,
                                      theta + math.radians(spec.yaw_deg), spec.size))
    road.start = road.pose_at(endpoint_margin)
    road.goal = road.pose_at(road.length - endpoint_margin)
    return road
