"""Manual keyboard-driven kinematic test, not a planner."""
import numpy as np
import matplotlib.pyplot as plt
from kinematics import step, rollout
from visualization import plot_road, draw_vehicle


def manual_drive(road, vehicle, world):
    fig, ax = plt.subplots(figsize=(11,7), layout='constrained')
    plot_road(road, ax, title='Manual drive | arrows: drive/steer • R: reset • S: save CSV')
    pose = road.start.copy()
    steering = 0.
    history = [pose.copy()]
    body, heading, rear = draw_vehicle(ax, vehicle, pose)
    trace, = ax.plot([], [], color='#6b45b3', lw=2, label='Driven path')
    label = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top', zorder=12)
    # Prevent Matplotlib's default 's' save dialog and arrow navigation.
    for key in ['keymap.save','keymap.back','keymap.forward','keymap.home']:
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ('s','left','right','up','down','r')]
    def refresh(message='Ready'):
        body.set_xy(vehicle.corners(pose))
        h = vehicle.heading_line(pose)
        heading.set_data(h[:,0], h[:,1]); rear.set_data([pose[0]], [pose[1]])
        data = np.array(history)
        trace.set_data(data[:,0], data[:,1])
        check = world.check_pose(pose)
        label.set_text(f'{message} | steering {np.degrees(steering):+.0f}° | clearance {check.clearance:.2f} m')
        fig.canvas.draw_idle()
    def on_key(event):
        nonlocal pose, steering, history
        key = event.key
        if key in ('left','right'):
            steering = float(np.clip(steering + np.deg2rad(5 if key=='left' else -5), -vehicle.max_steer, vehicle.max_steer))
        elif key in ('up','down'):
            distance = 0.25 if key=='up' else -0.25
            check = world.check_motion(pose, distance, steering)
            if not check.free:
                refresh('Blocked: ' + check.reason); return
            history.extend(rollout(pose, distance, steering, vehicle)[1:])
            pose = step(pose, distance, steering, vehicle)
        elif key == 'r':
            pose = road.start.copy(); steering = 0.; history = [pose.copy()]
        elif key == 's':
            np.savetxt('manual_path.csv', np.array(history), delimiter=',')
            refresh('Saved manual_path.csv'); return
        elif key == ' ': steering = 0.
        else: return
        refresh()
    fig.canvas.mpl_connect('key_press_event', on_key)
    refresh()
    ax.legend(loc='lower right', frameon=False)
    return fig
