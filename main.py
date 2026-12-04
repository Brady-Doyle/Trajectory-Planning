"""Road testbed: display the environment, vehicle and externally supplied paths."""
import argparse
import math
import numpy as np
import matplotlib.pyplot as plt
from environment import SCENARIOS, DEFAULT_TRACK, build_road
from vehicle import Vehicle
from visualization import plot_road, animate_path, validate_path, draw_checks, draw_distance_queries
from collision import CollisionWorld
from manual import manual_drive

ROAD_WIDTH = 6.0
ACTIVE_SCENARIO = 'u_turn'
CUSTOM_TRACK = DEFAULT_TRACK


def demo_path(road, spacing=0.3):
    """Visualization test ONLY: sample the road reference, not obstacle avoidance."""
    start, end = road.endpoint_margin, road.length - road.endpoint_margin
    return np.array([road.pose_at(s) for s in np.linspace(start, end,
                    math.ceil((end-start)/spacing)+1)])


def main():
    parser = argparse.ArgumentParser(description='Modular 2D road environment')
    parser.add_argument('--scenario', default=ACTIVE_SCENARIO, choices=['all','combined',*SCENARIOS])
    parser.add_argument('--modules', nargs='+', choices=SCENARIOS)
    parser.add_argument('--width', type=float, default=ROAD_WIDTH)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument('--demo-path', action='store_true', help='Draw reference poses, NOT a planned path')
    paths.add_argument('--path', help='CSV with three numeric columns x,y,theta (radians), no header')
    parser.add_argument('--animate', action='store_true')
    parser.add_argument('--manual', action='store_true', help='Keyboard-drive the car with checked bicycle motions')
    parser.add_argument('--distances', action='store_true', help='Show nearest geometry at start')
    parser.add_argument('--show-centerline', action='store_true')
    parser.add_argument('--save', help='PNG for static plot; GIF for animation')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    vehicle = Vehicle()
    animation = None
    if args.scenario == 'all' and not args.modules:
        if args.demo_path or args.path or args.animate or args.manual or args.distances:
            parser.error('Choose one scenario for path display or animation')
        rows = math.ceil(len(SCENARIOS)/3)
        fig, axes = plt.subplots(rows, 3, figsize=(13,3.3*rows), squeeze=False, layout='constrained')
        for ax, (name, scenario) in zip(axes.flat, SCENARIOS.items()):
            plot_road(build_road(name,width=args.width), ax, title=scenario.title,
                      vehicle=vehicle, show_centerline=args.show_centerline)
        for ax in list(axes.flat)[len(SCENARIOS):]:
            ax.set_visible(False)
        fig.suptitle(f'Modular road scenarios | {args.width:g} m road width', fontweight='bold')
    else:
        names = args.modules or (CUSTOM_TRACK if args.scenario == 'combined' else (args.scenario,))
        road = build_road(names,width=args.width)
        world = CollisionWorld(road, vehicle)
        print(f'Minimum turning radius: {vehicle.min_turn_radius:.2f} m')
        print('Start check:', world.check_pose(road.start), 'Goal check:', world.check_pose(road.goal))
        path = None
        path_label = 'Supplied path'
        if args.demo_path:
            path = demo_path(road)
            path_label = 'Reference demo (not planned)'
            if road.obstacles:
                print('WARNING: reference demo may intersect obstacles; checking geometry.')
        elif args.path:
            path = validate_path(np.loadtxt(args.path,delimiter=',',ndmin=2))
        checks = world.check_path(path) if path is not None else []
        if checks:
            rejected = sum(not c.free for c in checks)
            print(f'Geometry check: {len(checks)-rejected}/{len(checks)} segments accepted; {rejected} rejected')
            if rejected:
                print('First rejected segment:', next((i,c.reason) for i,c in enumerate(checks) if not c.free))
            print('Imported/demo path is not certified kinematically.')
        if args.manual:
            if path is not None or args.animate or args.no_show or args.save or args.distances:
                parser.error('--manual requires an interactive single-road display without path/export options')
            fig = manual_drive(road, vehicle, world)
        elif args.animate:
            if path is None:
                parser.error('--animate requires --demo-path or --path')
            fig, animation = animate_path(road,vehicle,path,path_label=path_label,
                                          show_centerline=args.show_centerline)
        else:
            fig, ax = plt.subplots(figsize=(11,7), layout='constrained')
            title = 'Combined track' if len(names)>1 else SCENARIOS[names[0]].title
            plot_road(road,ax,title=f'{title} | {road.width:g} m wide',vehicle=vehicle,
                      path=path,path_label=path_label,show_poses=path is not None,
                      show_centerline=args.show_centerline,show_modules=len(names)>1)
            if checks:
                draw_checks(ax, vehicle, path, checks)
            if args.distances:
                draw_distance_queries(ax, road.start[:2], world)
            ax.legend(loc='best',frameon=False)
        print('Start:',road.start,'Goal:',road.goal)
    if args.save:
        if animation is not None:
            if not args.save.lower().endswith('.gif'):
                parser.error('Use a .gif filename when saving an animation')
            animation.save(args.save, writer='pillow', fps=16)
        else:
            fig.savefig(args.save,dpi=150,bbox_inches='tight')
    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)

if __name__ == '__main__':
    main()
