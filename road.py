import numpy as np

# Road constants
CELL_SIZE = 0.1 # meters
MAP_SIZE_METRES = 10
BUFFER = round(1.7 / 2)  # meters 

LANE_WIDTH_METRES = 8
WALL_WIDTH_METRES = 0.5

SIZE = round(MAP_SIZE_METRES / CELL_SIZE)
MIDDLE = SIZE // 2

LANE_WIDTH = round(LANE_WIDTH_METRES / CELL_SIZE)
WALL_WIDTH = round(WALL_WIDTH_METRES / CELL_SIZE)

LEFT_WALL = MIDDLE - LANE_WIDTH // 2
RIGHT_WALL = LEFT_WALL + LANE_WIDTH

# Obstacle Constants
OBSTACLE_SIZE = round( 2*BUFFER/ CELL_SIZE)  # 2*buffer is the size of 1 car

def add_obstacles(map):
    row = SIZE - MIDDLE - OBSTACLE_SIZE // 2
    col = SIZE - MIDDLE - OBSTACLE_SIZE // 2
    map[row:row + OBSTACLE_SIZE, col:col + OBSTACLE_SIZE] = 1
    
    return map

def straight():
    start = (MIDDLE, 0)
    goal = (MIDDLE, SIZE - 1)

    map = np.zeros((SIZE, SIZE))

    map[LEFT_WALL - WALL_WIDTH:LEFT_WALL, 0:SIZE] = 1
    map[RIGHT_WALL:RIGHT_WALL + WALL_WIDTH, 0:SIZE] = 1

    return map, start, goal

def left():
    start = (MIDDLE, 0)
    goal = (0, MIDDLE)

    map = np.zeros((SIZE, SIZE)) 

    # Horizontal walls
    map[LEFT_WALL - WALL_WIDTH:LEFT_WALL, 0:LEFT_WALL] = 1
    map[RIGHT_WALL:RIGHT_WALL + WALL_WIDTH, 0:RIGHT_WALL] = 1

    # Vertical walls
    map[0:RIGHT_WALL, RIGHT_WALL: RIGHT_WALL + WALL_WIDTH] = 1
    map[0:LEFT_WALL, LEFT_WALL - WALL_WIDTH:LEFT_WALL] = 1

    return map, start, goal

def right():
    start = (MIDDLE, 0)
    goal = (SIZE - 1, MIDDLE)

    map = np.zeros((SIZE, SIZE))

    # Horizontal walls
    map[LEFT_WALL - WALL_WIDTH:LEFT_WALL, 0:RIGHT_WALL] = 1
    map[RIGHT_WALL:RIGHT_WALL + WALL_WIDTH, 0:LEFT_WALL] = 1

    # Vertical walls
    map[LEFT_WALL:SIZE, RIGHT_WALL: RIGHT_WALL + WALL_WIDTH] = 1
    map[RIGHT_WALL:SIZE, LEFT_WALL - WALL_WIDTH:LEFT_WALL] = 1

    return map, start, goal

def track():
    start = (MIDDLE, 0)
    goal = (SIZE * 2 - MIDDLE, 0)

    empty_map = np.zeros((SIZE, SIZE))
    straight_map, _, _ = straight()
    straight_map1, _, _ = straight()
    left_map, _, _ = left()
    right_map, _, _ = right()

    map = np.block([
        [straight_map, right_map],
        [add_obstacles(straight_map1), left_map],
    ])

    return map, start, goal
