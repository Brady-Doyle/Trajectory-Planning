import pathplan.classic as pp
from pathplan.core.map import GridMap
import numpy as np
import matplotlib.pyplot as plt
import road
from scipy.ndimage import distance_transform_edt

def path_planning(alg):

    # Build map
    map, start, goal = road.track()

    # Buffer map
    distance = distance_transform_edt(map == 0)
    grid_map = GridMap(distance < 10)

    # Check path planning algorithm
    if alg == 'A*':
        path_planner = pp.AStarPlanner(grid_map)
    elif alg == 'Dijkstra':
        path_planner = pp.DijkstraPlanner(grid_map)
    elif alg == 'RRT':
        path_planner = pp.RRTPlanner(grid_map)
    elif alg == 'APF':
        path_planner = pp.APFPlanner(grid_map)

    # Plan path
    path, _ = path_planner.plan(start, goal)
    path = np.array(path)

    #Plot results
    map = 1 - map
    plt.imshow(map * 100 + 25,cmap="gray", vmin=0, vmax=255)

    rows, cols = map.shape

    x_ticks = np.arange(0, cols, 100)
    y_ticks = np.arange(0, rows, 100)

    plt.xticks(x_ticks, [f"{x * road.CELL_SIZE:g}" for x in x_ticks])
    plt.yticks(y_ticks, [f"{y * road.CELL_SIZE:g}" for y in y_ticks])

    plt.xlabel("x (m)")
    plt.ylabel("y (m)")

    plt.scatter(start[1], start[0], color = 'green')
    plt.scatter(goal[1], goal[0], color = 'red')
    plt.plot(path[:, 1], path[:, 0], color='blue')
    plt.show()

path_planning('Dijkstra')
    
