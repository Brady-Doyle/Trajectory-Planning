"""Matplotlib visualization; all geometry comes from environment.py."""
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.animation import FuncAnimation


def plot_road(road, ax=None, title=None, show_centerline=False,
              show_modules=False, path=None, vehicle=None, pose=None,
              path_label="Path", show_poses=False):
    """Draw a road. Optional path is an N x 3 array of world poses."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    ax.add_patch(Polygon(road.polygon, closed=True, facecolor='#eef1f5',
                         edgecolor='none', zorder=1))
    for edge in (road.left_edge, road.right_edge):
        ax.plot(edge[:, 0], edge[:, 1], color='#263746', lw=1.6, zorder=3)
    for i in (0, -1):
        ax.plot([road.left_edge[i, 0], road.right_edge[i, 0]],
                [road.left_edge[i, 1], road.right_edge[i, 1]],
                color='#263746', lw=1, zorder=3)
    if show_centerline:
        ax.plot(road.centerline[:, 0], road.centerline[:, 1], '--',
                color='#8190a0', lw=1, zorder=2, label='Road reference')
    for obstacle in road.obstacles:
        style = dict(facecolor='#cf705a', edgecolor='#793c30', lw=1, zorder=4)
        if obstacle.kind == 'circle':
            ax.add_patch(Circle((obstacle.x, obstacle.y), obstacle.size[0], **style))
        elif obstacle.kind == 'box':
            ax.add_patch(Polygon(obstacle.corners(), closed=True, **style))
    if show_modules:
        for i, (name, start, end) in enumerate(road.modules):
            if i:
                a = road.pose_at(start, road.width / 2)
                b = road.pose_at(start, -road.width / 2)
                ax.plot([a[0], b[0]], [a[1], b[1]], ':', color='#64748b', lw=1)
            p = road.pose_at((start + end)/2, -road.width/2 - 1.1)
            ax.text(p[0], p[1], f'{i+1}. {name.replace("_", " ")}',
                    fontsize=8, ha='center', va='top', color='#394b59')
    for pose, color, label in ((road.start, '#1764b0', 'Start'),
                               (road.goal, '#16804a', 'Goal')):
        x, y, theta = pose
        ax.scatter(x, y, color=color, s=26, zorder=6, label=label)
        ax.quiver(x, y, 1.5*math.cos(theta), 1.5*math.sin(theta),
                  angles='xy', scale_units='xy', scale=1, color=color,
                  width=0.009, zorder=6)
    if path is not None:
        path = validate_path(path)
        ax.plot(path[:, 0], path[:, 1], color='#6b45b3', lw=2, zorder=5,
                label=path_label)
        if vehicle is not None and show_poses:
            for i in np.unique(np.linspace(0, len(path)-1, min(12, len(path)), dtype=int)):
                draw_vehicle(ax, vehicle, path[i], alpha=0.22)
    if vehicle is not None:
        draw_vehicle(ax, vehicle, (road.start if path is None else path[0]) if pose is None else pose)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.grid(alpha=0.16)
    ax.set_axisbelow(True)
    ax.autoscale_view()
    ax.margins(0.1)
    if title:
        ax.set_title(title, fontsize=11, fontweight='bold')
    return ax


def validate_path(path):
    """A path is a nonempty finite N x 3 array of [x, y, heading rad]."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) == 0 or not np.isfinite(path).all():
        raise ValueError('Path must be a nonempty finite N x 3 array')
    return path


def draw_vehicle(ax, vehicle, pose, alpha=1.0, color=None):
    """Draw body footprint, forward direction and rear axle marker."""
    body = Polygon(vehicle.corners(pose), closed=True, facecolor=color or '#81b7e8',
                   edgecolor='#164e82', lw=1.4, alpha=alpha, zorder=7)
    ax.add_patch(body)
    h = vehicle.heading_line(pose)
    heading, = ax.plot(h[:,0], h[:,1], color='#164e82', lw=1.5,
                       alpha=alpha, zorder=8)
    rear, = ax.plot([pose[0]], [pose[1]], 'o', color='#164e82', ms=3,
                    alpha=alpha, zorder=9)
    return body, heading, rear


def animate_path(road, vehicle, path, interval=60, path_label='Path', show_centerline=False):
    """Animate supplied poses, one pose per frame (not a timed trajectory)."""
    path = validate_path(path)
    fig, ax = plt.subplots(figsize=(11, 7), layout='constrained')
    plot_road(road, ax, path=path, path_label=path_label,
              show_centerline=show_centerline)
    body, heading, rear = draw_vehicle(ax, vehicle, path[0])
    trace, = ax.plot([], [], color='#164e82', lw=2.2, zorder=6, label='Travelled portion')
    label = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top')
    ax.legend(loc='lower right', frameon=False)
    def update(i):
        pose = path[i]
        body.set_xy(vehicle.corners(pose))
        h = vehicle.heading_line(pose)
        heading.set_data(h[:,0], h[:,1])
        rear.set_data([pose[0]], [pose[1]])
        trace.set_data(path[:i+1,0], path[:i+1,1])
        label.set_text(f'Pose {i+1}/{len(path)} | heading {np.degrees(pose[2]):.1f}°')
        return body, heading, rear, trace, label
    animation = FuncAnimation(fig, update, frames=len(path), interval=interval,
                              blit=False, repeat=True)
    return fig, animation


def draw_checks(ax, vehicle, path, checks):
    """Overlay geometrically rejected segments and their witness poses."""
    for i, check in enumerate(checks):
        if not check.free:
            if len(path) > 1:
                ax.plot(path[i:i+2, 0], path[i:i+2, 1], color='#c62828', lw=3, zorder=6,
                        label='Rejected segment' if not any(not c.free for c in checks[:i]) else '_nolegend_')
            draw_vehicle(ax, vehicle, check.pose, alpha=0.55, color='#f16b61')


def draw_distance_queries(ax, xy, world, max_distance=4.0):
    """Show nearest geometric points and free-space directions (not APF forces)."""
    for q in world.point_distances(xy):
        if abs(q.distance) > max_distance:
            continue
        ax.plot([xy[0], q.closest[0]], [xy[1], q.closest[1]], ':', color='#b7791f', lw=1.4, zorder=8)
        ax.scatter(*q.closest, color='#b7791f', s=12, zorder=8)
        ax.quiver(*xy, *q.direction, angles='xy', scale_units='xy', scale=1,
                  color='#b7791f', width=0.005, zorder=9)
