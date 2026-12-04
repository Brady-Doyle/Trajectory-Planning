"""Planner-independent geometric queries and conservative motion checks.

The road is a closed polygon; boundary contact counts as collision.
Circular obstacles are evaluated analytically, not approximated by polygons.
"""
from dataclasses import dataclass
import math
import numpy as np
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import nearest_points
from shapely.validation import explain_validity
from shapely.prepared import prep
from kinematics import step, wrap_angle

EPS = 1e-9


@dataclass(frozen=True)
class DistanceQuery:
    source: str
    distance: float  # signed point clearance: positive in free space
    closest: np.ndarray
    direction: np.ndarray  # unit vector towards increasing clearance (zero if undefined)


@dataclass(frozen=True)
class PoseCheck:
    free: bool
    clearance: float  # nearest gap in metres; zero when colliding
    source: str


@dataclass(frozen=True)
class MotionCheck:
    free: bool
    reason: str
    fraction: float  # witness parameter, not necessarily earliest collision
    pose: np.ndarray


class CollisionWorld:
    def __init__(self, road, vehicle):
        self.road, self.vehicle = road, vehicle
        self.region = Polygon(road.polygon)
        if not self.region.is_valid or self.region.is_empty or self.region.area <= 0:
            raise ValueError('Invalid road corridor: ' + explain_validity(self.region))
        self.boundary = self.region.boundary
        self.walls = [("left wall", LineString(road.left_edge)),
                      ("right wall", LineString(road.right_edge)),
                      ("entrance", LineString([road.left_edge[0], road.right_edge[0]])),
                      ("exit", LineString([road.left_edge[-1], road.right_edge[-1]]))]
        self.prepared = prep(self.region)
        self.obstacles = []
        for i, obstacle in enumerate(road.obstacles):
            label = f'obstacle {i+1} ({obstacle.kind})'
            if obstacle.kind == 'circle':
                if obstacle.size[0] <= 0:
                    raise ValueError('Circle radius must be positive')
                self.obstacles.append((label, obstacle, Point(obstacle.x, obstacle.y)))
            elif obstacle.kind == 'box':
                poly = Polygon(obstacle.corners())
                if not poly.is_valid or min(obstacle.size) <= 0:
                    raise ValueError('Invalid box obstacle')
                self.obstacles.append((label, obstacle, poly))
            else:
                raise ValueError(f'Unsupported obstacle: {obstacle.kind}')

    def check_pose(self, pose):
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError('Expected finite pose [x, y, theta]')
        footprint = Polygon(self.vehicle.corners(pose))
        gap = footprint.distance(self.boundary)
        if not self.prepared.contains(footprint) or gap <= EPS:
            return PoseCheck(False, 0., 'road boundary')
        nearest = 'road boundary'
        for label, obstacle, geometry in self.obstacles:
            d = footprint.distance(geometry)
            if obstacle.kind == 'circle':
                d -= obstacle.size[0]
            if d <= EPS:
                return PoseCheck(False, 0., label)
            if d < gap:
                gap, nearest = d, label
        return PoseCheck(True, float(gap), nearest)

    def in_collision(self, pose):
        return not self.check_pose(pose).free

    @staticmethod
    def _boundary_query(label, xy, point, boundary, free_side):
        nearest = np.array(nearest_points(point, boundary)[1].coords[0])
        delta = xy - nearest
        norm = np.linalg.norm(delta)
        sign = 1 if free_side else -1
        return DistanceQuery(label, float(sign * norm), nearest,
                             sign * delta / norm if norm > EPS else np.zeros(2))

    def point_distances(self, xy, all_walls=False):
        """One signed distance and outward/free-space direction per obstacle,
        plus nearest road boundary (including end caps). If all_walls is True,
        return each wall/end cap separately for an interior point.
        Point, not footprint.
        Useful for APF; independently enforce vehicle collision constraints.
        Direction can be nonunique or zero at degenerate positions.
        """
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('Expected finite [x, y]')
        p = Point(xy)
        queries = [self._boundary_query('road boundary', xy, p, self.boundary,
                                        self.region.covers(p))]
        if all_walls and self.region.contains(p):
            queries = [self._boundary_query(label, xy, p, wall, True) for label, wall in self.walls]
        for label, obstacle, geometry in self.obstacles:
            if obstacle.kind == 'circle':
                center = np.array([obstacle.x, obstacle.y])
                delta = xy - center
                norm = np.linalg.norm(delta)
                direction = delta / norm if norm > EPS else np.zeros(2)
                closest = center + obstacle.size[0] * (direction if norm > EPS else np.array([1., 0.]))
                queries.append(DistanceQuery(label, float(norm-obstacle.size[0]), closest, direction))
            else:
                queries.append(self._boundary_query(label, xy, p, geometry.boundary,
                                                     not geometry.contains(p)))
        return queries

    def _check_curve(self, pose_at, movement_bound, tolerance):
        """Certify intervals with a Lipschitz bound on all body-point motion.
        If an interval cannot be certified at tolerance, reject conservatively.
        movement_bound is an upper bound over the whole unit parameter interval.
        """
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Tolerance must be positive')
        for t in (0., 1.):
            pose = pose_at(t)
            check = self.check_pose(pose)
            if not check.free:
                return MotionCheck(False, check.source, t, pose)
        def recurse(a, b):
            t = (a + b) / 2
            pose = pose_at(t)
            check = self.check_pose(pose)
            if not check.free:
                return MotionCheck(False, check.source, t, pose)
            bound = movement_bound * (b-a) / 2
            if check.clearance > bound + EPS:
                return None
            if bound <= tolerance:
                return MotionCheck(False, 'uncertified clearance near ' + check.source, t, pose)
            return recurse(a, t) or recurse(t, b)
        failure = recurse(0., 1.)
        return failure or MotionCheck(True, 'clear', 1., pose_at(1.))

    def check_motion(self, pose, distance, steering, tolerance=0.005):
        """Check continuous constant-steering bicycle arc, not just endpoints."""
        pose = np.asarray(pose, dtype=float)
        step(pose, distance, steering, self.vehicle)  # validate command
        delta = distance * math.tan(steering) / self.vehicle.wheelbase
        bound = abs(distance) + self.vehicle.footprint_radius * abs(delta)
        return self._check_curve(lambda t: step(pose, distance*t, steering, self.vehicle), bound, tolerance)

    def check_segment(self, a, b, tolerance=0.005):
        """Check linear XY / shortest-angle interpolation of supplied poses.
        This is a geometry check only, not a kinematic feasibility check.
        """
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite([a,b]).all():
            raise ValueError('Expected finite pose endpoints')
        delta = b-a
        delta[2] = wrap_angle(delta[2])
        bound = np.linalg.norm(delta[:2]) + self.vehicle.footprint_radius * abs(delta[2])
        return self._check_curve(lambda t: a+t*delta, bound, tolerance)

    def check_path(self, path, tolerance=0.005):
        """Return list of per-segment checks; one pose check for singleton path."""
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 3 or not len(path) or not np.isfinite(path).all():
            raise ValueError('Expected nonempty finite N x 3 path')
        if len(path) == 1:
            check = self.check_pose(path[0])
            return [MotionCheck(check.free, 'clear' if check.free else check.source, 0., path[0])]
        return [self.check_segment(a,b,tolerance) for a,b in zip(path[:-1],path[1:])]
