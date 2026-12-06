import pathplan.classic as pp
from pathplan.core.map import GridMap
import csv
import numpy as np
import matplotlib.pyplot as plt

def path_planning(alg, start, goal):

    # Build map
    map = np.zeros((1000, 1000), dtype=int)

    # Add obstacles
    map[44:45, 10:90] = 1
    map[55:56, 10:90] = 1
    map[50:52, 40:42] = 1
    grid_map = GridMap(map)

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

    # Plot results
    map = 1 - map
    plt.imshow(map * 100 + 25,cmap="gray", vmin=0, vmax=255)
    plt.scatter(start[1], start[0], color = 'green')
    plt.scatter(goal[1], goal[0], color = 'red')
    plt.plot(path[:, 1], path[:, 0], color='blue')
    plt.show()

path_planning('APF', (50, 10), (50, 50))
    
