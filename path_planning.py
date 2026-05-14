import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


class Obstacle:
    def __init__(self, center, radius):
        self.center = np.array(center, dtype=float)
        self.radius = radius


class Environment:
    def __init__(self, width, height, robot_radius, start, goal):
        self.width       = width
        self.height      = height
        self.robot_radius = robot_radius
        self.start       = np.array(start, dtype=float)
        self.goal        = np.array(goal,  dtype=float)
        self.obstacles   = []

    def add_obstacle(self, obstacle):
        self.obstacles.append(obstacle)


class EnvCostFunction:
    def __init__(self, env, num_control_points, resolution):
        self.env                = env
        self.num_control_points = num_control_points
        self.resolution         = resolution

    def __call__(self, x):
        env        = self.env
        num_cp     = self.num_control_points
        resolution = self.resolution

        # Decode control points (normalized 0-1 → actual coordinates)
        cx = x[:num_cp]  * env.width
        cy = x[num_cp:]  * env.height

        # Full waypoints: start → control points → goal
        px = np.concatenate([[env.start[0]], cx, [env.goal[0]]])
        py = np.concatenate([[env.start[1]], cy, [env.goal[1]]])

        # Cumulative arc-length parameterization
        t = np.zeros(len(px))
        for i in range(1, len(px)):
            t[i] = t[i-1] + np.hypot(px[i] - px[i-1], py[i] - py[i-1])

        if t[-1] == 0:
            return np.inf, None

        t /= t[-1]

        # Interpolate path
        fx = interp1d(t, px, kind='linear')
        fy = interp1d(t, py, kind='linear')

        ts     = np.linspace(0, 1, resolution)
        path_x = fx(ts)
        path_y = fy(ts)

        sol = {'x': path_x, 'y': path_y}

        # Path length
        length = np.sum(np.hypot(np.diff(path_x), np.diff(path_y)))

        # Collision penalty
        collision_cost = 0.0
        for obs in env.obstacles:
            for i in range(len(path_x)):
                d         = np.hypot(path_x[i] - obs.center[0], path_y[i] - obs.center[1])
                clearance = obs.radius + env.robot_radius
                if d < clearance:
                    collision_cost += (clearance - d) ** 2

        cost = length + 1000.0 * collision_cost

        return cost, {'sol': sol, 'length': length}


def plot_environment(env):
    ax = plt.gca()
    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.set_aspect('equal')

    for obs in env.obstacles:
        circle = plt.Circle(obs.center, obs.radius, color='black')
        ax.add_patch(circle)

    plt.plot(*env.start, 'rs', markersize=10, label='Start')
    plt.plot(*env.goal,  'gs', markersize=10, label='Goal')
    plt.legend()


def plot_path(sol, color='b'):
    line, = plt.plot(sol['x'], sol['y'], color=color, linewidth=2)
    plt.pause(0.01)
    return line


def update_path(sol, path_line):
    path_line.set_xdata(sol['x'])
    path_line.set_ydata(sol['y'])
    plt.pause(0.01)