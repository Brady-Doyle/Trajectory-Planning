# Road planning testbed — planner-ready foundation

For free-space / unstructured planners such as APF and RRT in a bounded road.
The centreline constructs the road geometry only; no planner is required to
follow it. No planning algorithm is implemented. Units: metres, radians, and
positive counterclockwise angles. Pose `[x,y,theta]` refers to rear axle centre.

## Installation and use

```sh
python -m pip install -r requirements.txt
python main.py --scenario all
python main.py --scenario combined
python main.py --scenario u_turn --demo-path
python main.py --scenario single --demo-path
python main.py --scenario single --path example_path.csv
python main.py --scenario u_turn --demo-path --animate
python main.py --scenario single --manual
python main.py --scenario single --distances
python -m unittest -v
```

In manual mode click the plot, then use left/right to change steering by 5 degrees,
up/down to move forward/back by 0.25 m, space to centre steering, R to reset and S
to save `manual_path.csv` (overwrites previous manual export). Motion is rejected
if not collision-free. This is a discrete keyboard test, not a real-time simulator.

`--demo-path` samples the road centreline solely to test the display. It may
intersect obstacles. Static plots show rejected segments/witness poses in red.
`--path` accepts a headerless CSV with x,y,theta columns. Both paths receive
geometric checks, not kinematic certification. Animation displays poses in order,
not a physical time trajectory; it may show invalid poses and reports geometric
checks in the console. `--save image.png --no-show` exports a static plot; use
`--save movie.gif --no-show` for animation (Pillow comes with Matplotlib).
`--show-centerline` optionally shows the road construction reference.

## Modules

- `environment.py`: road primitives, ten scenarios, world obstacles, road polygon.
- `vehicle.py`: dimensions, rear axle reference, footprint, steering limit.
- `kinematics.py`: exact constant-steering bicycle motion and sampled rollout.
- `collision.py`: collision checks, clearance and signed point distances, swept
  motion checks, path geometry checks. Shapely handles polygons; circles are exact.
- `visualization.py`: draw roads, cars, paths, geometry diagnostics and animation.
- `manual.py`: keyboard-driven bicycle motion with collision checks.
- `main.py`: command-line entry point.
- `test_framework.py`: automated unit tests.

Default car: 2.4 m length, 1 m width, 1.7 m wheelbase, 0.35 m overhangs,
30 degree maximum steering (minimum rear axle radius 2.94 m). Start and goal
are 2.5 m from the end caps to accommodate the front of the car; increase the
margin if vehicle geometry changes. All ten scenarios and the combined track
have collision-free default endpoints. This does not prove every track solvable.

## Planner API

```python
import numpy as np
from environment import build_road
from vehicle import Vehicle
from collision import CollisionWorld
from kinematics import step, rollout
from visualization import plot_road
import matplotlib.pyplot as plt

road = build_road('single')
vehicle = Vehicle()
world = CollisionWorld(road, vehicle)
q = road.start.copy()

# For a prospective planner: point distances at rear axle, including both walls.
for query in world.point_distances(q[:2], all_walls=True):
    print(query.source, query.distance, query.direction)

# Test one motion; this is not a planner.
steering = np.deg2rad(10)
distance = 0.5
if world.check_motion(q, distance, steering).free:
    path = rollout(q, distance, steering, vehicle)
    q = step(q, distance, steering, vehicle)
    plot_road(road, vehicle=vehicle, path=path, show_poses=True)
    plt.show()
```

`world.check_pose(q)` returns `free`, `clearance` (zero if colliding), and nearest
or colliding `source`. `world.in_collision(q)` is the Boolean inverse.
`world.point_distances(xy)` returns signed distances to the nearest road boundary
and each obstacle, nearest points and unit directions toward increasing clearance.
With `all_walls=True`, interior points get independent left/right/end-cap queries;
exterior points still get the nearest boundary query. Point distances are not body
clearances; ties can be ambiguous, and at exact boundaries or circle centres a
direction can be zero. No attractive or repulsive forces are implemented.

`world.check_motion(q, ds, delta)` tests an entire exact constant-steering arc,
not just the endpoints. Reverse uses negative ds. Steering is radians and must
be within the limit. A conservative bound on body-point displacement certifies
intervals; unresolved gaps at the default 5 mm bound are rejected. `fraction`
and `pose` identify a witness, not necessarily the earliest collision. Touching
walls/obstacles is collision. `world.check_path(path)` returns per-segment results
for linear XY and shortest-angle interpolation; it does NOT prove bicycle
feasibility. Use check_motion for actual bicycle commands. Positive clearance
is relative to the sampled road polygon, not exact continuous road arcs.

## Scope

Static 2D obstacles only. No speed/acceleration, steering rate, dynamics,
localization, sensing, controller, time parameterization, or planning algorithms.
The road width is constant and the curved boundaries are sampled at 0.15 m or
finer. CollisionWorld rejects invalid/self-intersecting road polygons; some
custom scenario combinations may need reconfiguration. Manual key events were
smoke-tested with a non-interactive backend, not a live desktop GUI.
