import math
import random
import matplotlib.pyplot as plt
import numpy as np

show_animation = True

class RRT:
    """
    Class for RRT planning
    """
    class Node:
        """
        RRT Node
        """
        def __init__(self, x, y):
            self.x = x
            self.y = y
            self.path_x = []
            self.path_y = []
            self.parent = None

    class AreaBounds:
        def __init__(self, area):
            self.xmin = float(area[0])
            self.xmax = float(area[1])
            self.ymin = float(area[2])
            self.ymax = float(area[3])

    def __init__(self,
                 start,
                 goal,
                 obstacle_list,
                 rand_area,
                 expand_dis=5.0,        # Increased for larger map scale
                 path_resolution=1.0,   # Adjusted for larger map scale
                 goal_sample_rate=5,
                 max_iter=3000,         # Increased iterations for complex maze
                 play_area=None
                 ):
        self.start = self.Node(start[0], start[1])
        self.end = self.Node(goal[0], goal[1])
        self.min_rand = rand_area[0]
        self.max_rand = rand_area[1]
        if play_area is not None:
            self.play_area = self.AreaBounds(play_area)
        else:
            self.play_area = None
        self.expand_dis = expand_dis
        self.path_resolution = path_resolution
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.obstacle_list = obstacle_list
        self.node_list = []

    def planning(self, animation=True):
        self.node_list = [self.start]
        for i in range(self.max_iter):
            rnd_node = self.get_random_node()
            nearest_ind = self.get_nearest_node_index(
                self.node_list, rnd_node)
            nearest_node = self.node_list[nearest_ind]
            new_node = self.steer(nearest_node, rnd_node,
                                  self.expand_dis)
            if self.check_if_outside_play_area(new_node,
                                              self.play_area) and \
               self.check_collision(new_node,
                                    self.obstacle_list):
                self.node_list.append(new_node)

            if animation and i % 50 == 0: # Reduced animation frequency for rendering speed
                self.draw_graph(rnd_node)

            if self.calc_dist_to_goal(self.node_list[-1].x,
                                      self.node_list[-1].y) <= self.expand_dis:
                final_node = self.steer(self.node_list[-1],
                                        self.end, self.expand_dis)
                if self.check_collision(final_node,
                                        self.obstacle_list):
                    self.node_list.append(final_node)
                    return self.generate_final_course(
                        len(self.node_list) - 1)

            if animation and i % 50 == 0:
                self.draw_graph(rnd_node)
        return None  # cannot find path

    def steer(self, from_node, to_node, extend_length=float("inf")):
        new_node = self.Node(from_node.x, from_node.y)
        d, theta = self.calc_distance_and_angle(new_node, to_node)
        new_node.path_x = [new_node.x]
        new_node.path_y = [new_node.y]

        if extend_length > d:
            extend_length = d

        n_expand = math.floor(extend_length / self.path_resolution)
        for _ in range(n_expand):
            new_node.x += self.path_resolution * math.cos(theta)
            new_node.y += self.path_resolution * math.sin(theta)
            new_node.path_x.append(new_node.x)
            new_node.path_y.append(new_node.y)

        d, _ = self.calc_distance_and_angle(new_node, to_node)
        if d <= self.path_resolution:
            new_node.path_x.append(to_node.x)
            new_node.path_y.append(to_node.y)
            new_node.x = to_node.x
            new_node.y = to_node.y

        new_node.parent = from_node
        return new_node

    def generate_final_course(self, goal_ind):
        path = [[self.end.x, self.end.y]]
        node = self.node_list[goal_ind]
        while node.parent is not None:
            path.append([node.x, node.y])
            node = node.parent
        path.append([node.x, node.y])
        return path

    def calc_dist_to_goal(self, x, y):
        dx = x - self.end.x
        dy = y - self.end.y
        return math.hypot(dx, dy)

    def get_random_node(self):
        if random.randint(0, 100) > self.goal_sample_rate:
            rnd = self.Node(
                random.uniform(self.min_rand, self.max_rand),
                random.uniform(self.min_rand, self.max_rand))
        else:
            rnd = self.Node(self.end.x, self.end.y)
        return rnd

    def draw_graph(self, rnd=None):
        plt.clf()
        plt.gcf().canvas.mpl_connect(
            'key_release_event',
            lambda event: [exit(0) if event.key == 'escape' else None])
        if rnd is not None:
            plt.plot(rnd.x, rnd.y, "^k")
        for node in self.node_list:
            if node.parent:
                plt.plot(node.path_x, node.path_y, "-g")
        
        for (ox, oy, size) in self.obstacle_list:
            self.plot_circle(ox, oy, size, color="-k") 

        if self.play_area is not None:
            plt.plot([self.play_area.xmin, self.play_area.xmax,
                      self.play_area.xmax, self.play_area.xmin,
                      self.play_area.xmin],
                     [self.play_area.ymin, self.play_area.ymin,
                      self.play_area.ymax, self.play_area.ymax,
                      self.play_area.ymin],
                     "-k")

        plt.plot(self.start.x, self.start.y, "og", markersize=8) 
        plt.plot(self.end.x, self.end.y, "xb", markersize=8)     
        plt.axis("equal")
        plt.axis([-20, 70, -20, 70]) 
        plt.grid(True)
        plt.pause(0.001)

    @staticmethod
    def plot_circle(x, y, size, color="-b"):
        deg = list(range(0, 360, 45)) 
        deg.append(0)
        xl = [x + size * math.cos(np.deg2rad(d)) for d in deg]
        yl = [y + size * math.sin(np.deg2rad(d)) for d in deg]
        plt.plot(xl, yl, color)

    @staticmethod
    def get_nearest_node_index(node_list, rnd_node):
        dlist = [(node.x - rnd_node.x)**2 + (node.y - rnd_node.y)**2
                 for node in node_list]
        minind = dlist.index(min(dlist))
        return minind

    @staticmethod
    def check_if_outside_play_area(node, play_area):
        if play_area is None:
            return True
        if node.x < play_area.xmin or node.x > play_area.xmax or \
           node.y < play_area.ymin or node.y > play_area.ymax:
            return False
        else:
            return True

    @staticmethod
    def check_collision(node, obstacleList):
        if node is None:
            return False
        for (ox, oy, size) in obstacleList:
            dx_list = [ox - x for x in node.path_x]
            dy_list = [oy - y for y in node.path_y]
            d_list = [dx * dx + dy * dy for (dx, dy) in
                      zip(dx_list, dy_list)]
            if min(d_list) <= size**2:
                return False
        return True

    # --- THIS WAS THE MISSING FUNCTION! ---
    @staticmethod
    def calc_distance_and_angle(from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        d = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        return d, theta


def generate_wall(start_pos, end_pos, radius=1.0, step=1.0):
    """Helper function to create a line of circular obstacles"""
    wall = []
    x1, y1 = start_pos
    x2, y2 = end_pos
    dist = math.hypot(x2 - x1, y2 - y1)
    num_points = int(dist / step) + 1
    
    for i in range(num_points):
        t = i / max(1, num_points - 1)
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        wall.append((x, y, radius))
    return wall

def main():
    print("start " + __file__)
    
    # ==== Build Map from Figure 1 ====
    obstacleList = []
    wall_radius = 1.0
    
    # Outer Boundaries
    obstacleList.extend(generate_wall((-10, -10), (60, -10), wall_radius)) # Bottom
    obstacleList.extend(generate_wall((-10, 60), (60, 60), wall_radius))   # Top
    obstacleList.extend(generate_wall((-10, -10), (-10, 60), wall_radius)) # Left
    obstacleList.extend(generate_wall((60, -10), (60, 60), wall_radius))   # Right
    
    # Inner Maze Walls (read from grid)
    obstacleList.extend(generate_wall((-10, 40), (10, 40), wall_radius))
    obstacleList.extend(generate_wall((10, 40), (10, 20), wall_radius))
    obstacleList.extend(generate_wall((10, 20), (30, 20), wall_radius))
    obstacleList.extend(generate_wall((30, 20), (30, 5), wall_radius))
    obstacleList.extend(generate_wall((10, 5), (30, 5), wall_radius))
    
    obstacleList.extend(generate_wall((30, 60), (30, 40), wall_radius))
    obstacleList.extend(generate_wall((30, 40), (40, 40), wall_radius))
    
    obstacleList.extend(generate_wall((40, 5), (60, 5), wall_radius))
    # =================================

    rrt = RRT(
        start=[0, 30],      # Green dot in Figure 1
        goal=[50, 50],      # Blue X in Figure 1
        rand_area=[-15, 65],
        obstacle_list=obstacleList
    )
    
    path = rrt.planning(animation=show_animation)
    
    if path is None:
        print("Cannot find path")
    else:
        print("Found path!!")
        if show_animation:
            rrt.draw_graph()
            plt.plot([x for (x, y) in path], [y for (x, y) in path], '-r', linewidth=2)
            plt.grid(True)
            plt.pause(0.01)
            plt.show()

if __name__ == '__main__':
    main()