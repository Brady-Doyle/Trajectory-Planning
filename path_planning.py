import pathplan.classic as pp
from pathplan.core.map import GridMap
import numpy as np
import matplotlib.pyplot as plt
import road
from scipy.ndimage import distance_transform_edt
from time import perf_counter, process_time

# Build map
map, start, goal = road.track()

# Buffer map
buffer_cells = round(road.BUFFER / road.CELL_SIZE)
distance = distance_transform_edt(map == 0)
grid_map = GridMap(distance < buffer_cells)

# Check path planning algorithm
alg = 'RRT'  # Options: 'A*', 'Dijkstra', 'RRT', 'APF'
if alg == 'A*':
    path_planner = pp.AStarPlanner(grid_map)
elif alg == 'Dijkstra':
    path_planner = pp.DijkstraPlanner(grid_map)
elif alg == 'RRT':
    path_planner = pp.RRTPlanner(grid_map)
elif alg == 'APF':
    path_planner = pp.APFPlanner(grid_map)

# Plan path and measure time

wall_start = perf_counter()
cpu_start = process_time()

path, explored = path_planner.plan(start, goal)
print(f"Explored entries: {len(explored)}")
cpu_seconds = process_time() - cpu_start
elapsed_seconds = perf_counter() - wall_start

print(f"Planning time: {elapsed_seconds:.4f} s")
print(f"CPU time: {cpu_seconds:.4f} s")

path = np.asarray(path, dtype=float)

# Differences between consecutive (row, column) positions.
steps = np.diff(path, axis=0)
distance_metres = np.linalg.norm(steps, axis=1).sum() * road.CELL_SIZE

print(f"Path distance: {distance_metres:.2f} m")

#Plot results
map = 1 - map
rows, cols = np.asarray(path, dtype=int).T
map[rows, cols] = 2
distance = distance_transform_edt(map != 2)
map[distance < buffer_cells] = 2

plt.imshow(map * 100 + 25,cmap="gray", vmin=0, vmax=255)

rows, cols = map.shape

x_ticks = np.arange(0, cols, 100)
y_ticks = np.arange(0, rows, 100)

plt.xticks(x_ticks, [f"{x * road.CELL_SIZE:g}" for x in x_ticks])
plt.yticks(y_ticks, [f"{y * road.CELL_SIZE:g}" for y in y_ticks])

plt.xlabel("x (m)")
plt.ylabel("y (m)")

plt.scatter(start[1], start[0], color = 'green', label = 'Start')
plt.scatter(goal[1], goal[0], color = 'red', label = 'Goal')
plt.plot(path[:, 1], path[:, 0], color = 'blue', linewidth = 2, label = 'Path')
plt.legend()
plt.show()
