from turtle import width

import pathplan.classic as pp
from pathplan.core.map import GridMap
import csv
import numpy as np
import matplotlib.pyplot as plt

# Initialize plot constants
SIZE = 1000
MIDDLE = int(SIZE / 2)
CELL_SIZE = 0.1 # meters
LANE_WIDTH = 4 * int(1 / CELL_SIZE) # meters * pixels
WALL_WIDTH = 1 * int(1 / CELL_SIZE) # meters * pixels
LEFT_WALL = int(MIDDLE - LANE_WIDTH / 2)
RIGHT_WALL = int(MIDDLE + LANE_WIDTH / 2)

class Road():
    def __init__(self, kind):
        self.kind = kind

        # Initialize map
        if self.kind != "track":
            self.map = np.zeros((SIZE, SIZE))
        else:
            self.map = np.zeros((SIZE * 4, SIZE*4))

        if self.kind == 'straight':
            self.start = (MIDDLE, 0)
            self.goal = (MIDDLE, SIZE - 1)

            self.map[LEFT_WALL - WALL_WIDTH:LEFT_WALL, 0:SIZE] = 1
            self.map[RIGHT_WALL:RIGHT_WALL + WALL_WIDTH, 0:SIZE] = 1

        elif self.kind == 'left':
            self.start = (MIDDLE, 0)
            self.goal = (0, MIDDLE)

            # Horizontal walls
            self.map[LEFT_WALL - WALL_WIDTH:LEFT_WALL, 0:LEFT_WALL] = 1
            self.map[RIGHT_WALL:RIGHT_WALL + WALL_WIDTH, 0:RIGHT_WALL] = 1

            # Vertical walls
            self.map[0:RIGHT_WALL + 1, RIGHT_WALL: RIGHT_WALL + WALL_WIDTH] = 1
            self.map[0:LEFT_WALL + 1, LEFT_WALL - WALL_WIDTH:LEFT_WALL + 1] = 1

        elif self.kind == 'right':
            self.start = (MIDDLE, 0)
            self.goal = (SIZE - 1, MIDDLE)

            # Horizontal walls
            self.map[LEFT_WALL - WALL_WIDTH:LEFT_WALL, 0:RIGHT_WALL] = 1
            self.map[RIGHT_WALL:RIGHT_WALL + WALL_WIDTH, 0:LEFT_WALL] = 1

            # Vertical walls
            self.map[LEFT_WALL:SIZE, RIGHT_WALL: RIGHT_WALL + WALL_WIDTH] = 1
            self.map[RIGHT_WALL:SIZE, LEFT_WALL - WALL_WIDTH:LEFT_WALL + 1] = 1

class Obstacle():
    def __init__(self, kind):
        self.kind = kind

        if kind == 'circle':
                self.x = 0
                self.y = 0
                self.size = (1, 1)

        elif kind == 'box':
            self.x = 0
            self.y = 0
            self.size = (1, 1)

def path_planning(alg, kind):

    # Build map
    road = Road(kind)
    grid_map = GridMap(road.map)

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
    path, _ = path_planner.plan(road.start, road.goal)
    path = np.array(path)

    # Plot results
    map = 1 - road.map
    plt.imshow(map * 100 + 25,cmap="gray", vmin=0, vmax=255)
    plt.scatter(road.start[1], road.start[0], color = 'green')
    plt.scatter(road.goal[1], road.goal[0], color = 'red')
    plt.plot(path[:, 1], path[:, 0], color='blue')
    plt.show()

path_planning('RRT', 'left')
    
