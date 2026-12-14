# region: package imports
import os
import time
import numpy as np
import threading
import heapq
import math
import multiprocessing
import queue

# environment objects
import cv2
from qvl.qlabs import QuanserInteractiveLabs
from qvl.qcar2 import QLabsQCar2
from qvl.free_camera import QLabsFreeCamera
from qvl.real_time import QLabsRealTime
from qvl.basic_shape import QLabsBasicShape
from qvl.system import QLabsSystem
from qvl.walls import QLabsWalls
from qvl.qcar_flooring import QLabsQCarFlooring
from qvl.stop_sign import QLabsStopSign
from qvl.yield_sign import QLabsYieldSign
from qvl.roundabout_sign import QLabsRoundaboutSign
from qvl.crosswalk import QLabsCrosswalk
from qvl.traffic_cone import QLabsTrafficCone
from qvl.person import QLabsPerson
from qvl.traffic_light import QLabsTrafficLight
from hal.utilities.image_processing import ImageProcessing
from pal.products.qcar import QCar, QCarGPS, QCarCameras
from pal.utilities.math import wrap_to_pi
from hal.content.qcar_functions import QCarEKF
from custom_roadmap import CustomRoadMap
from perception_module import run_perception

# --- CONFIGURATION ---
# Reduced speed to prevent missing turns at roundabouts (loop-de-loop issue)
BASE_SPEED = 1.0
SPEED_OPTIONS = [1.0, 1.25, 1.5]
V_REF = BASE_SPEED
BASE_STEERING_K = 0.35
STEERING_K = BASE_STEERING_K
CONTROLLER_RATE = 100
REANCHOR_LOOKAHEAD_WPS = 120
TAXI_HUB_POS = [-1.319, -0.485, 0.006]
STOP_SIGN_MIN_WIDTH = 50
YIELD_SIGN_MIN_WIDTH = 60
STOP_SIGN_WAIT_TIME_S = 3.0
YIELD_SIGN_WAIT_TIME_S = 0.5
SIGN_REARM_TIME_S = 0.25
STALE_OBJECT_TIMEOUT = 1.5
RED_LIGHT_MIN_WIDTH = 18
RED_LIGHT_MIN_HEIGHT = 30
PEDESTRIAN_MIN_WIDTH_FOR_STOP = 20

VALID_WAYPOINT_BOX_HALF_SIZE = 0.1
ROADMAP_WAYPOINTS = None
ENABLE_PEDESTRIANS = False
ENABLE_CONE = True

DRAW_ALL_ROADS = False  # Draw entire road network
PATH_SAMPLE_STEP = 10  # plot every Nth waypoint
PATH_Z = 0.02
STARTING_POSITION = [-1.205, -0.83, 0.005]
STARTING_ORIENTATION_DEG = [0, 0, -44.7]
NAV_DEBUG = False
NAV_DEBUG_INTERVAL_S = 0.25
INITIAL_ESTIMATE_POSE = [
    STARTING_POSITION[0],
    STARTING_POSITION[1],
    np.deg2rad(STARTING_ORIENTATION_DEG[2]),
]

# Map localization overlay
SHOW_LOCALIZATION_WINDOW = True
MAP_WINDOW_NAME = "Vehicle Localization"
MAP_WORLD_X_MIN = -2.5
MAP_WORLD_X_MAX = 2.5
MAP_WORLD_Y_MIN = -1.0
MAP_WORLD_Y_MAX = 5.0
MAP_SHAPE_SCALE_X = 1.05
MAP_SHAPE_SCALE_Y = 1.00
MAP_PIXEL_OFFSET_X = -25
MAP_PIXEL_OFFSET_Y = -40
MAP_WINDOW_MAX_WIDTH = 1024
MAP_WINDOW_MAX_HEIGHT = 1301
SHOW_LOCALIZATION_TRAIL = True
LOCALIZATION_TRAIL_COLOR = (0, 255, 0)
LOCALIZATION_TRAIL_MAX_POINTS = None
LOCALIZATION_TRAIL_MIN_PIXEL_STEP = 2
LOCALIZATION_TRAIL_MAX_PIXEL_JUMP = 35
LOCALIZATION_SPIKE_CONSECUTIVE_LIMIT = 5
LOCALIZATION_DRAW_WHEN_STOPPED = False
LOCALIZATION_STOPPED_SPEED_EPS = 0.02
MAP_BASE_IMAGE = None
MAP_WINDOW_INITIALIZED = False
LOCALIZATION_REFRESH_HZ = 20
LATEST_LOCALIZATION_POSE = None
LATEST_LOCALIZATION_MOVING = True
LOCALIZATION_TRAIL_PIXELS = []
LOCALIZATION_CONSECUTIVE_SPIKES = 0
LOCALIZATION_POSE_LOCK = threading.Lock()
LOCALIZATION_STOP_EVENT = threading.Event()

# Crosswalk rectangles (min_x, max_x, min_y, max_y)
CROSSWALK_RECTS = [
    (-2.067, -1.52, 0.070, 0.314),
    (1.311, 1.591, 0.564, 1.25),
    (0.64, 0.87, 0.614, 1.3),
    (-0.209, 0.512, 1.455, 1.699),
    (-0.629, -0.358, 0.587, 1.265),
    (-0.25, 0.548, 0.2, 0.434),
]

# Colors [R, G, B]
MAGENTA = [1.0, 0.0, 1.0]
GREEN = [0.0, 1.0, 0.0]
BLUE = [0.0, 0.0, 1.0]
ORANGE = [1.0, 0.5, 0.0]
input_data = {
    "pickup": None,
    "dropoff": None,
    "ready": False,
    "speed": V_REF,
    "steering_k": STEERING_K,
    "pedestrians_configured": False,
    "cone_configured": False,
}
light_debug_print_requested = threading.Event()


NODE_COORDS = {
    0: (0.000, -0.167),
    1: (0.265, -0.167),
    2: (1.113, -1.06),
    3: (1.067, -0.826),
    4: (2.204, -0.242),
    5: (1.966, -0.213),
    6: (0.958, 1.085),
    7: (1.274, 0.765),
    8: (-0.99, 1.06),
    9: (-0.902, 0.799),
    10: (-1.319, -0.485),
    11: (0.018, 2.021),
    12: (-0.003, 1.852),
    13: (0.284, 1.92),
    14: (2.225, 3.028),
    15: (1.959, 1.911),
    16: (0.903, 3.573),
    17: (1.495, 3.093),
    18: (0.536, 2.926),
    19: (0.84, 2.868),
    20: (-0.071, 4.414),
    21: (-0.075, 4.179),
    22: (-1.968, 2.653),
    23: (-1.685, 2.418),
}


def pedestrian_patrol(person, start_location, end_location, speed):
    """
    Controls a person to walk back and forth.
    Calculates wait time manually to avoid timeouts at low speeds.
    """
    distance = math.sqrt(
        (end_location[0] - start_location[0]) ** 2
        + (end_location[1] - start_location[1]) ** 2
        + (end_location[2] - start_location[2]) ** 2
    )

    travel_time = (distance / speed) * 1.2

    while True:
        try:
            person.move_to(location=end_location, speed=speed, waitForConfirmation=True)
            time.sleep(travel_time)
            time.sleep(2)

            person.move_to(
                location=start_location, speed=speed, waitForConfirmation=True
            )
            time.sleep(travel_time)
            time.sleep(2)

        except Exception as e:
            print(f"Pedestrian patrol interrupted: {e}")
            break


def camera_thread_worker(camera):
    """Independent thread to keep the camera feed alive constantly."""
    print("Camera Feed Thread Started")
    while True:
        # 1. Update the camera buffer
        camera.readAll()

        # 2. Get the latest frame
        croppedRGB = camera.csiLeft.imageData[350:820, :]
        hsvBuf = cv2.cvtColor(croppedRGB, cv2.COLOR_BGR2HSV)
        yellow_bin = ImageProcessing.binary_thresholding(
            hsvBuf, np.array([0, 0, 200]), np.array([45, 255, 255])
        )

        # Detect White
        white_bin = ImageProcessing.binary_thresholding(
            hsvBuf, np.array([0, 0, 200]), np.array([180, 50, 255])
        )

        # Combine them so the car sees both types of lines
        binaryImage = cv2.bitwise_or(yellow_bin, white_bin)
        cv2.imshow("Combined Lane Detection", binaryImage)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("l"):
            light_debug_print_requested.set()


def _load_map_base_image():
    global MAP_BASE_IMAGE
    if MAP_BASE_IMAGE is not None:
        return MAP_BASE_IMAGE

    script_dir = os.path.dirname(os.path.abspath(__file__))
    map_path = os.path.join(script_dir, "roadmap_plain.png")
    base = cv2.imread(map_path, cv2.IMREAD_COLOR)
    if base is None:
        print(f"[Map] Could not load map image: {map_path}")
        return None

    MAP_BASE_IMAGE = base
    return MAP_BASE_IMAGE


def _world_to_map_pixel(x, y, width, height):
    x_norm = (x - MAP_WORLD_X_MIN) / (MAP_WORLD_X_MAX - MAP_WORLD_X_MIN)
    y_norm = (y - MAP_WORLD_Y_MIN) / (MAP_WORLD_Y_MAX - MAP_WORLD_Y_MIN)

    # Shape calibration around map center (0.5, 0.5)
    # X > 1.0 widens trace, X < 1.0 narrows trace.
    x_norm = ((x_norm - 0.5) * MAP_SHAPE_SCALE_X) + 0.5
    y_norm = ((y_norm - 0.5) * MAP_SHAPE_SCALE_Y) + 0.5

    x_norm = float(np.clip(x_norm, 0.0, 1.0))
    y_norm = float(np.clip(y_norm, 0.0, 1.0))

    px = int(round(x_norm * (width - 1)))
    py = int(round((1.0 - y_norm) * (height - 1)))
    px = int(np.clip(px + MAP_PIXEL_OFFSET_X, 0, width - 1))
    py = int(np.clip(py + MAP_PIXEL_OFFSET_Y, 0, height - 1))
    return px, py


def _fit_map_for_window(image):
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return image, 1.0

    scale_w = MAP_WINDOW_MAX_WIDTH / float(w)
    scale_h = MAP_WINDOW_MAX_HEIGHT / float(h)
    scale = min(scale_w, scale_h, 1.0)

    if scale >= 0.999:
        return image, 1.0

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def update_localization_window(x, y, th=None):
    global MAP_WINDOW_INITIALIZED, LOCALIZATION_TRAIL_PIXELS, LOCALIZATION_CONSECUTIVE_SPIKES
    if not SHOW_LOCALIZATION_WINDOW:
        return

    base = _load_map_base_image()
    if base is None:
        return

    frame, scale = _fit_map_for_window(base)
    h, w = frame.shape[:2]
    px, py = _world_to_map_pixel(x, y, w, h)

    if SHOW_LOCALIZATION_TRAIL:
        if not LOCALIZATION_TRAIL_PIXELS:
            LOCALIZATION_TRAIL_PIXELS.append((px, py))
            LOCALIZATION_CONSECUTIVE_SPIKES = 0
        else:
            last_x, last_y = LOCALIZATION_TRAIL_PIXELS[-1]
            pixel_step = float(np.hypot(px - last_x, py - last_y))
            if pixel_step >= LOCALIZATION_TRAIL_MIN_PIXEL_STEP:
                is_spike = (
                    LOCALIZATION_TRAIL_MAX_PIXEL_JUMP is not None
                    and pixel_step > LOCALIZATION_TRAIL_MAX_PIXEL_JUMP
                )
                if is_spike:
                    LOCALIZATION_CONSECUTIVE_SPIKES += 1
                    if (
                        LOCALIZATION_CONSECUTIVE_SPIKES
                        >= LOCALIZATION_SPIKE_CONSECUTIVE_LIMIT
                    ):
                        LOCALIZATION_TRAIL_PIXELS.append((px, py))
                        LOCALIZATION_CONSECUTIVE_SPIKES = 0
                else:
                    LOCALIZATION_TRAIL_PIXELS.append((px, py))
                    LOCALIZATION_CONSECUTIVE_SPIKES = 0

        if (
            LOCALIZATION_TRAIL_MAX_POINTS is not None
            and len(LOCALIZATION_TRAIL_PIXELS) > LOCALIZATION_TRAIL_MAX_POINTS
        ):
            LOCALIZATION_TRAIL_PIXELS = LOCALIZATION_TRAIL_PIXELS[
                -LOCALIZATION_TRAIL_MAX_POINTS:
            ]

        if len(LOCALIZATION_TRAIL_PIXELS) >= 2:
            trail_pts = np.array(LOCALIZATION_TRAIL_PIXELS, dtype=np.int32).reshape(
                (-1, 1, 2)
            )
            cv2.polylines(
                frame,
                [trail_pts],
                False,
                LOCALIZATION_TRAIL_COLOR,
                max(1, int(round(2 * scale))),
            )

    dot_radius = max(5, int(round(8 * scale)))
    cv2.circle(frame, (px, py), dot_radius, (0, 0, 255), -1)
    if th is not None:
        heading_len = max(14, int(round(22 * scale)))
        heading_thickness = max(1, int(round(2 * scale)))
        hx = int(round(px + heading_len * np.cos(th)))
        hy = int(round(py - heading_len * np.sin(th)))
        cv2.arrowedLine(
            frame,
            (px, py),
            (hx, hy),
            (0, 255, 255),
            heading_thickness,
            tipLength=0.35,
        )

    if not MAP_WINDOW_INITIALIZED:
        cv2.namedWindow(MAP_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(MAP_WINDOW_NAME, max(1, w // 2), h)
        MAP_WINDOW_INITIALIZED = True

    cv2.imshow(MAP_WINDOW_NAME, frame)
    cv2.waitKey(1)


def publish_localization_pose(x, y, th=None, moving=True):
    global LATEST_LOCALIZATION_POSE, LATEST_LOCALIZATION_MOVING
    if not SHOW_LOCALIZATION_WINDOW:
        return
    with LOCALIZATION_POSE_LOCK:
        LATEST_LOCALIZATION_POSE = (
            float(x),
            float(y),
            None if th is None else float(th),
        )
        LATEST_LOCALIZATION_MOVING = bool(moving)


def publish_localization_pose_if_moving(x, y, th=None, speed=None, force=False):
    if force or LOCALIZATION_DRAW_WHEN_STOPPED or speed is None:
        publish_localization_pose(x, y, th, moving=True)
        return

    moving = abs(float(speed)) > LOCALIZATION_STOPPED_SPEED_EPS
    publish_localization_pose(x, y, th, moving=moving)


def localization_window_worker():
    global LOCALIZATION_TRAIL_PIXELS, LOCALIZATION_CONSECUTIVE_SPIKES
    LOCALIZATION_TRAIL_PIXELS = []
    LOCALIZATION_CONSECUTIVE_SPIKES = 0
    period = 1.0 / max(LOCALIZATION_REFRESH_HZ, 1)
    while not LOCALIZATION_STOP_EVENT.is_set():
        pose = None
        moving = True
        with LOCALIZATION_POSE_LOCK:
            pose = LATEST_LOCALIZATION_POSE
            moving = LATEST_LOCALIZATION_MOVING

        if pose is not None and (LOCALIZATION_DRAW_WHEN_STOPPED or moving):
            update_localization_window(pose[0], pose[1], pose[2])

        time.sleep(period)

    try:
        cv2.destroyWindow(MAP_WINDOW_NAME)
    except Exception:
        pass
    finally:
        global MAP_WINDOW_INITIALIZED
        MAP_WINDOW_INITIALIZED = False


import math
import heapq

# Ensure NODE_COORDS is defined in your scope (as per your previous setup)


class CityGraph:
    def __init__(self):
        # Full Adjacency List
        self.edges = {
            0: [2],
            1: [7, 8, 13],
            2: [4],
            3: [1],
            4: [6, 14],
            5: [3],
            6: [0, 8, 13],
            7: [5, 14],
            8: [10, 23],
            9: [0, 7, 13],
            10: [1, 2],
            11: [12],
            12: [0, 7, 8],
            13: [19],
            14: [16, 20],
            15: [5, 6],
            16: [17, 18],
            17: [15, 16, 20],
            18: [11],
            19: [17],
            20: [22],
            21: [16],
            22: [9, 10],
            23: [21],
        }

    def _point_segment_distance(self, px, py, x1, y1, x2, y2):
        """Calculates Euclidean distance from point to segment."""
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return math.hypot(px - x1, py - y1)

        t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
        t = max(0, min(1, t))  # Clamp to segment

        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        return math.hypot(px - closest_x, py - closest_y)

    def _is_on_right_side(self, px, py, x1, y1, x2, y2):
        v_x = x2 - x1
        v_y = y2 - y1
        p_x = px - x1
        p_y = py - y1
        cross_product = v_x * p_y - v_y * p_x
        return cross_product <= 0

    def get_closest_edge(self, x, y):
        best_edge = None
        min_score = float("inf")

        # 1. Find the spatially closest node
        closest_node = None
        min_node_dist = float("inf")
        for n_id, n_coords in NODE_COORDS.items():
            d = math.hypot(x - n_coords[0], y - n_coords[1])
            if d < min_node_dist:
                min_node_dist = d
                closest_node = n_id

        # 2. Evaluate all edges
        for u, neighbors in self.edges.items():
            for v in neighbors:
                p1 = NODE_COORDS.get(u)
                p2 = NODE_COORDS.get(v)
                if not p1 or not p2:
                    continue

                # Geometric calculations
                dist = self._point_segment_distance(x, y, p1[0], p1[1], p2[0], p2[1])
                is_right = self._is_on_right_side(x, y, p1[0], p1[1], p2[0], p2[1])

                score = dist
                TOLERANCE = 0.15

                # Standard "Old Code" Logic
                if u == closest_node or v == closest_node:
                    if is_right or dist < TOLERANCE:
                        score -= 100.0

                if not is_right and dist > TOLERANCE:
                    score += 100.0

                # --- FINAL SURGICAL FIX (Protected) ---

                # Check best score
                if score < min_score:
                    min_score = score
                    best_edge = (u, v)

        if best_edge is None:
            return (10, 1)

        return best_edge

    def find_shortest_path(self, start_node, end_node):
        """Standard Dijkstra Implementation"""
        queue = [(0, start_node, [])]
        visited = set()
        min_cost = {node: float("inf") for node in self.edges}
        min_cost[start_node] = 0

        while queue:
            cost, current, path = heapq.heappop(queue)
            if current in visited:
                continue
            visited.add(current)

            path = path + [current]
            if current == end_node:
                return path

            if current in self.edges:
                for neighbor in self.edges[current]:
                    p1 = NODE_COORDS.get(current)
                    p2 = NODE_COORDS.get(neighbor)
                    weight = (
                        math.hypot(p1[0] - p2[0], p1[1] - p2[1]) if p1 and p2 else 1.0
                    )

                    if cost + weight < min_cost.get(neighbor, float("inf")):
                        min_cost[neighbor] = cost + weight
                        heapq.heappush(queue, (cost + weight, neighbor, path))
        return None


# --- End Graph Logic ---


class SpeedController:
    def __init__(self, kp=0.04, ki=0.15):
        self.maxThrottle = 1.0
        self.kp = kp
        self.ki = ki
        self.ei = 0

    def update(self, v, v_ref, dt):
        e = v_ref - v
        self.ei += dt * e
        self.ei = np.clip(self.ei, -0.2, 0.2)
        return np.clip(self.kp * e + self.ki * self.ei, 0.0, self.maxThrottle)


class SteeringController:
    def __init__(
        self, waypoints, k=0.6, cyclic=False
    ):  # Increased Gain k=0.6 for tighter turns
        self.maxSteeringAngle = np.pi / 6
        self.wp = waypoints
        self.N = len(waypoints[0, :])
        self.wpi = 0
        self.k = k
        self.cyclic = cyclic

    def update(self, p, th, speed):
        calc_speed = max(speed, 0.2)
        # Re-anchor only within a forward window to avoid cross-path index teleports.
        wp_points = self.wp[:2, :].T
        search_start = max(0, self.wpi)
        search_end = min(self.N - 1, self.wpi + REANCHOR_LOOKAHEAD_WPS)
        local_points = wp_points[search_start : search_end + 1]
        if local_points.shape[0] > 0:
            nearest_rel = int(np.argmin(np.linalg.norm(local_points - p[:2], axis=1)))
            nearest_idx = search_start + nearest_rel
            if nearest_idx > self.wpi:
                self.wpi = nearest_idx

        wp_1 = self.wp[:, np.mod(self.wpi, self.N - 1)]
        wp_2 = self.wp[:, np.mod(self.wpi + 1, self.N - 1)]
        v_seg = wp_2 - wp_1
        v_mag = np.linalg.norm(v_seg)
        v_uv = v_seg / v_mag if v_mag > 0 else np.array([1, 0])
        tangent = np.arctan2(v_uv[1], v_uv[0])
        s = np.dot(p - wp_1, v_uv)

        # --- FIX START ---
        # Calculate distance to the next waypoint (wp_2)
        dist_to_next_wp = np.linalg.norm(p - wp_2)

        # Dynamic threshold: Allow cutting corners on long segments (up to 1.0m),
        # but require precision on short Bezier segments (limited by v_mag).
        switch_threshold = min(v_mag, 1.0)

        # Switch if we pass the line OR if we are close enough to the endpoint
        if s >= v_mag or dist_to_next_wp < switch_threshold:
            if self.cyclic or self.wpi < self.N - 2:
                self.wpi += 1
        else:
            # If the next waypoint is behind us, jump forward to reduce loop-de-loops
            heading = np.array([np.cos(th), np.sin(th)])
            to_next = wp_2[:2] - p[:2]
            if np.dot(heading, to_next) < -0.1 and (
                self.cyclic or self.wpi < self.N - 2
            ):
                self.wpi += 1
        # --- FIX END ---

        ep = wp_1 + v_uv * s
        ct = ep - p
        side_dir = wrap_to_pi(np.arctan2(ct[1], ct[0]) - tangent)
        ect = np.linalg.norm(ct) * np.sign(side_dir)
        psi = wrap_to_pi(tangent - th)
        steering = psi + np.arctan2(self.k * ect, calc_speed)
        return np.clip(
            wrap_to_pi(steering), -self.maxSteeringAngle, self.maxSteeringAngle
        )


def wait_keep_alive(qcar, gps, ekf, duration):
    start_time = time.time()
    dt = 1.0 / CONTROLLER_RATE
    print(f"Waiting for {duration} seconds...")
    while time.time() - start_time < duration:
        qcar.read()
        if gps.readGPS():
            y_gps = np.array([gps.position[0], gps.position[1], gps.orientation[2]])
            ekf.update([qcar.motorTach, 0], dt, y_gps, qcar.gyroscope[2])
        else:
            ekf.update([qcar.motorTach, 0], dt, None, qcar.gyroscope[2])
        publish_localization_pose_if_moving(
            ekf.x_hat[0, 0],
            ekf.x_hat[1, 0],
            ekf.x_hat[2, 0],
            speed=qcar.motorTach,
        )
        qcar.write(0, 0)
        time.sleep(dt)


def draw_all_roads(qlabs, roadmap, sample_step=10, z=0.02):
    """Draw all edges in the roadmap as green path overlays."""
    overlay_shape = QLabsBasicShape(qlabs)
    actor_id = 1000  # start id for road network markers

    for edge in roadmap.edges:
        if edge.waypoints is None or edge.waypoints.size == 0:
            continue

        for i in range(0, edge.waypoints.shape[1], sample_step):
            x = float(edge.waypoints[0, i])
            y = float(edge.waypoints[1, i])
            overlay_shape.spawn_id_degrees(
                actorNumber=actor_id,
                location=[x, y, z],
                rotation=[0, 0, 0],
                scale=[0.02, 0.02, 0.002],
                configuration=1,  # green color
                waitForConfirmation=False,
            )
            actor_id += 1
            if actor_id > 9000:  # safety limit
                return


def generate_bezier_path(start_pt, exit_vector, end_pt, num_points=20):
    v_norm = np.linalg.norm(exit_vector)
    unit_v = exit_vector / v_norm if v_norm > 0 else np.array([1, 0])

    # Vector from start to end
    diff = np.array(end_pt) - np.array(start_pt)
    dist = np.linalg.norm(diff)

    # Check if target is "behind" us. If so, reduce control distance to avoid looping.
    dot_prod = np.dot(unit_v, diff)

    control_dist = min(dist * 0.5, 1.0)

    # Place Control Point
    control_pt = start_pt + (unit_v * control_dist)

    t = np.linspace(0, 1, num_points)
    curve = []
    for ti in t:
        pt = (
            ((1 - ti) ** 2) * np.array(start_pt)
            + 2 * (1 - ti) * ti * control_pt
            + (ti**2) * np.array(end_pt)
        )
        curve.append(pt)
    return np.array(curve).T


def drive_to_start_pose(
    qcar,
    gps,
    ekf,
    speed_ctrl,
    car_actor,
    start_position,
    start_yaw_deg,
    position_tolerance=0.05,
    yaw_tolerance_deg=5.0,
    max_seconds=20.0,
):
    dt = 1.0 / CONTROLLER_RATE
    target_xy = np.array(start_position[:2], dtype=float)
    target_yaw = wrap_to_pi(np.deg2rad(start_yaw_deg))
    max_steer = np.pi / 6

    def update_state():
        qcar.read()
        if gps.readGPS():
            y_gps = np.array([gps.position[0], gps.position[1], gps.orientation[2]])
            ekf.update([qcar.motorTach, 0], dt, y_gps, qcar.gyroscope[2])
        else:
            ekf.update([qcar.motorTach, 0], dt, None, qcar.gyroscope[2])
        publish_localization_pose_if_moving(
            ekf.x_hat[0, 0],
            ekf.x_hat[1, 0],
            ekf.x_hat[2, 0],
            speed=qcar.motorTach,
        )
        return ekf.x_hat[0, 0], ekf.x_hat[1, 0], ekf.x_hat[2, 0]

    # car_actor.set_led_strip_uniform(GREEN)

    x, y, _ = update_state()
    current_xy = np.array([x, y], dtype=float)
    if np.linalg.norm(target_xy - current_xy) > position_tolerance:
        t = np.linspace(0.0, 1.0, 20)
        path = (current_xy[None, :] * (1.0 - t[:, None])) + (
            target_xy[None, :] * t[:, None]
        )
        waypoints = path.T
        steer_ctrl = SteeringController(waypoints=waypoints, k=0.4, cyclic=False)
        steer_ctrl.wpi = int(
            np.argmin(np.linalg.norm(waypoints.T - current_xy, axis=1))
        )

        start_time = time.time()
        while time.time() - start_time < max_seconds:
            x, y, th = update_state()
            p_front = np.array([x, y]) + np.array([np.cos(th), np.sin(th)]) * 0.2
            v = qcar.motorTach
            thr = speed_ctrl.update(v, V_REF, dt)
            str_ang = steer_ctrl.update(p_front, th, v)
            qcar.write(thr, str_ang)

            if np.linalg.norm(np.array([x, y]) - target_xy) <= position_tolerance:
                qcar.write(0, 0)
                break
            if steer_ctrl.wpi >= steer_ctrl.N - 2:
                qcar.write(0, 0)
                break

            time.sleep(dt)

    yaw_tolerance = np.deg2rad(yaw_tolerance_deg)
    align_start = time.time()
    while time.time() - align_start < max_seconds:
        x, y, th = update_state()
        v = qcar.motorTach
        yaw_error = wrap_to_pi(target_yaw - th)
        if abs(yaw_error) <= yaw_tolerance:
            qcar.write(0, 0)
            break

        steering = np.clip(1.5 * yaw_error, -max_steer, max_steer)
        thr = speed_ctrl.update(v, V_REF, dt)
        qcar.write(thr, steering)
        time.sleep(dt)

    qcar.write(0, 0)


def drive_to_target_hybrid(
    qcar,
    gps,
    ekf,
    node_sequence,
    final_coord,
    speed_ctrl,
    car_actor,
    perception_queue,
    steering_k=None,
):
    # car_actor.set_led_strip_uniform(GREEN)
    dt = 1.0 / CONTROLLER_RATE
    roadmap = CustomRoadMap()
    stop_sign_start_time = 0
    yield_sign_start_time = 0
    stop_sign_last_seen_time = 0
    yield_sign_last_seen_time = 0
    is_stopped_for_sign = False
    is_stopped_for_yield = False
    last_perception_update = time.time()
    current_detections = []
    CENTER_MIN_X = 300
    CENTER_MAX_X = 400
    CAMERA_FRAME_WIDTH = 820
    CONE_CENTER_THIRD_MIN_X = CAMERA_FRAME_WIDTH / 3.0
    CONE_CENTER_THIRD_MAX_X = 2.0 * CAMERA_FRAME_WIDTH / 3.0
    CONE_AVOID_LEFT_STEER = np.deg2rad(18.0)
    CONE_AVOID_RIGHT_STEER = np.deg2rad(-18.0)
    CONE_AVOID_PHASE_DURATION_S = 1.5
    CONE_AVOID_COOLDOWN_S = 1.0
    CONE_AVOID_TARGET_SPEED = 0.6

    cone_avoid_active = False
    cone_avoid_start_time = 0.0
    cone_avoid_cooldown_until = 0.0

    if node_sequence:
        path_waypoints = roadmap.generate_path(node_sequence)
    else:
        qcar.read()
        path_waypoints = np.array([[ekf.x_hat[0, 0]], [ekf.x_hat[1, 0]]])

    # Find which waypoint on the path is closest to the target coordinate
    path_points_2d = path_waypoints[:2, :].T  # Convert to (N, 2)
    distances_to_target = np.linalg.norm(path_points_2d - np.array(final_coord), axis=1)
    closest_idx = int(np.argmin(distances_to_target))
    print(
        f"Path has {path_waypoints.shape[1]} waypoints. Closest to {final_coord} is waypoint {closest_idx} at distance {distances_to_target[closest_idx]:.3f}m"
    )

    # Truncate path to stop at that waypoint
    truncated_waypoints = path_waypoints[:, : closest_idx + 1]

    if steering_k is None:
        steering_k = STEERING_K

    # Follow the truncated roadmap path
    steer_ctrl = SteeringController(
        waypoints=truncated_waypoints, k=steering_k, cyclic=False
    )
    print(f"Navigating path {node_sequence} -> Stop at waypoint {closest_idx}")

    qcar.read()
    if gps.readGPS():
        y_gps = np.array([gps.position[0], gps.position[1], gps.orientation[2]])
        ekf.update([qcar.motorTach, 0], dt, y_gps, qcar.gyroscope[2])
    else:
        ekf.update([qcar.motorTach, 0], dt, None, qcar.gyroscope[2])

    current_pos = np.array([ekf.x_hat[0, 0], ekf.x_hat[1, 0]])
    start_idx = int(
        np.argmin(np.linalg.norm(truncated_waypoints[:2, :].T - current_pos, axis=1))
    )
    steer_ctrl.wpi = start_idx
    print(f"Starting at waypoint {start_idx} (closest to current position)")
    last_nav_debug_print_time = 0.0
    last_debug_wpi = int(steer_ctrl.wpi)
    if NAV_DEBUG:
        print(
            f"[NavDebug] start | nodes={node_sequence} final={final_coord} "
            f"wps={truncated_waypoints.shape[1]} start_wpi={steer_ctrl.wpi}"
        )

    ped_stop_latched = False
    ped_stop_start_time = 0.0
    ped_clear_start_time = 0.0

    PEDESTRIAN_X_MIN = 100
    PEDESTRIAN_X_MAX = 450
    PED_CLEAR_TIME_S = 1.0
    PED_MIN_STOP_TIME_S = 0.5

    while True:
        try:
            while not perception_queue.empty():
                data = perception_queue.get_nowait()
                current_detections = data.get("detections", [])
                last_perception_update = time.time()
        except queue.Empty:
            pass
        qcar.read()

        if gps.readGPS():
            y_gps = np.array([gps.position[0], gps.position[1], gps.orientation[2]])
            ekf.update([qcar.motorTach, 0], dt, y_gps, qcar.gyroscope[2])
        else:
            ekf.update([qcar.motorTach, 0], dt, None, qcar.gyroscope[2])

        x, y, th = ekf.x_hat[0, 0], ekf.x_hat[1, 0], ekf.x_hat[2, 0]
        v = qcar.motorTach
        publish_localization_pose_if_moving(x, y, th, speed=v)
        should_stop = False
        current_time = time.time()
        stop_reasons = []

        # A. Stop Signs
        # Check if we see a stop sign close enough
        stop_sign_visible = False
        red_light_visible = False
        green_light_visible = False
        yield_sign_visible = False
        yellow_light_visible = False
        pedestrian_visible = False
        cone_detected_center = False
        for obj in current_detections:
            if obj["class"] == "pedestrian":
                if (
                    obj["width"] > PEDESTRIAN_MIN_WIDTH_FOR_STOP
                    and PEDESTRIAN_X_MIN < obj["x"] < PEDESTRIAN_X_MAX
                ):
                    pedestrian_visible = True
            if obj["class"] == "stop_sign":
                # print("stop sign width: ", obj["width"])
                if obj["width"] > STOP_SIGN_MIN_WIDTH:
                    stop_sign_visible = True
                    stop_sign_last_seen_time = current_time
            if obj["class"] == "yield_sign":
                # print("yield sign width: ", obj["width"])
                if obj["width"] > YIELD_SIGN_MIN_WIDTH:
                    yield_sign_visible = True
                    yield_sign_last_seen_time = current_time
            # if obj["class"] == "red_light":
            #     if (
            #         obj["width"] > RED_LIGHT_MIN_WIDTH
            #         and obj["height"] > RED_LIGHT_MIN_HEIGHT
            #         and CENTER_MIN_X < obj["x"] < CENTER_MAX_X
            #     ):
            #         red_light_visible = True
            # if obj["class"] == "green_light":
            #     if (
            #         obj["width"] > RED_LIGHT_MIN_WIDTH
            #         and obj["height"] > RED_LIGHT_MIN_HEIGHT
            #         and CENTER_MIN_X < obj["x"] < CENTER_MAX_X
            #     ):
            #         green_light_visible = True
            # if obj["class"] == "yellow_light":
            #     if (
            #         obj["width"] > RED_LIGHT_MIN_WIDTH
            #         and obj["height"] > RED_LIGHT_MIN_HEIGHT
            #         and CENTER_MIN_X < obj["x"] < CENTER_MAX_X
            #     ):
            #         yellow_light_visible = True

            if (
                obj["class"] == "green_light"
                and 480 > obj["x"] > 335
                and 32 > obj["height"] > 26
                and 18 > obj["width"] > 10
            ):
                # print(str(obj["class"]) + " light x is: " + str(obj["x"]))
                # print(str(obj["class"]) + " light height is: " + str(obj["height"]))
                # print(str(obj["class"]) + " light width is: " + str(obj["width"]))
                # print("Green light detected - allowing movement")
                should_stop = False
                stop_reasons = []

            if (
                (obj["class"] == "red_light" or obj["class"] == "yellow_light")
                and 480 > obj["x"] > 335
                and 32 > obj["height"] > 26
                and 18 > obj["width"] > 10
            ):
                # print(str(obj["class"]) + " light x is: " + str(obj["x"]))
                # print(str(obj["class"]) + " light height is: " + str(obj["height"]))
                # print(str(obj["class"]) + " light width is: " + str(obj["width"]))
                # print(f"{obj['class'].capitalize()} detected - stopping")
                should_stop = True
                stop_reasons.append(f"{obj['class']}")
            if(
                obj["class"] == "cone"
                and CONE_CENTER_THIRD_MIN_X < obj["x"] < CONE_CENTER_THIRD_MAX_X
                and obj["height"] > 75
                and obj["width"] > 75
            ):
                cone_detected_center = True

        if light_debug_print_requested.is_set():
            light_debug_print_requested.clear()
            light_detections = [
                obj
                for obj in current_detections
                if obj["class"] in ("cone")
            ]
            if light_detections:
                print("Cone snapshot (button press):")
                for obj in light_detections:
                    print(
                        f"  {obj['class']}: width={obj['width']}, height={obj['height']}, x={obj['x']}"
                    )
            else:
                print("Cone snapshot (button press): no cones detected")

        if yield_sign_visible and not is_stopped_for_yield:
            # Start timer if not already stopped
            should_stop = True
            stop_reasons.append("yield_sign")
            if yield_sign_start_time == 0:
                yield_sign_start_time = current_time
            elif current_time - yield_sign_start_time > YIELD_SIGN_WAIT_TIME_S:
                is_stopped_for_yield = True  # Timer done, we can go
                yield_sign_start_time = 0
        elif (
            not yield_sign_visible
            and current_time - yield_sign_last_seen_time > SIGN_REARM_TIME_S
        ):
            # Re-arm after sign has been out of view briefly
            yield_sign_start_time = 0
            is_stopped_for_yield = False
        if stop_sign_visible and not is_stopped_for_sign:
            # Start timer if not already stopped
            should_stop = True
            stop_reasons.append("stop_sign")
            if stop_sign_start_time == 0:
                stop_sign_start_time = current_time
            elif current_time - stop_sign_start_time > STOP_SIGN_WAIT_TIME_S:
                is_stopped_for_sign = True  # Timer done, we can go
                stop_sign_start_time = 0
        elif (
            not stop_sign_visible
            and current_time - stop_sign_last_seen_time > SIGN_REARM_TIME_S
        ):
            # Re-arm after sign has been out of view briefly
            stop_sign_start_time = 0
            is_stopped_for_sign = False

        if pedestrian_visible:
            ped_stop_latched = True
            ped_clear_start_time = 0.0
            if ped_stop_start_time == 0.0:
                ped_stop_start_time = current_time

        if ped_stop_latched:
            should_stop = True
            stop_reasons.append("pedestrian")

            stopped_long_enough = (
                current_time - ped_stop_start_time
            ) >= PED_MIN_STOP_TIME_S
            clear_now = not pedestrian_visible

            if stopped_long_enough and clear_now:
                if ped_clear_start_time == 0.0:
                    ped_clear_start_time = current_time
                elif (current_time - ped_clear_start_time) >= PED_CLEAR_TIME_S:
                    ped_stop_latched = False
                    ped_stop_start_time = 0.0
                    ped_clear_start_time = 0.0

        if (
            cone_detected_center
            and not cone_avoid_active
            and current_time >= cone_avoid_cooldown_until
        ):
            cone_avoid_active = True
            cone_avoid_start_time = current_time

        cone_avoid_steer = 0.0
        if cone_avoid_active:
            cone_avoid_elapsed = current_time - cone_avoid_start_time
            if cone_avoid_elapsed < CONE_AVOID_PHASE_DURATION_S:
                cone_avoid_steer = CONE_AVOID_LEFT_STEER
            elif cone_avoid_elapsed < (2.0 * CONE_AVOID_PHASE_DURATION_S):
                cone_avoid_steer = CONE_AVOID_RIGHT_STEER
            else:
                cone_avoid_active = False
                cone_avoid_cooldown_until = current_time + CONE_AVOID_COOLDOWN_S

        if cone_avoid_active:
            should_stop = False
            stop_reasons = []

        # if red_light_visible:
        #     should_stop = True
        # if green_light_visible and should_stop == True:
        #     should_stop = False
        # if pedestrian_visible:
        #     should_stop = True
        # Reduced Lookahead (0.2) combined with lower speed helps catch tight turns

        segment_heading_error_deg = 0.0
        heading_alignment = 0.0
        if steer_ctrl.N > 1:
            seg_idx = min(max(steer_ctrl.wpi, 0), steer_ctrl.N - 2)
            seg_start = steer_ctrl.wp[:2, seg_idx]
            seg_end = steer_ctrl.wp[:2, seg_idx + 1]
            seg_vec = seg_end - seg_start
            seg_norm = np.linalg.norm(seg_vec)
            if seg_norm > 1e-6:
                seg_uv = seg_vec / seg_norm
                heading_vec = np.array([np.cos(th), np.sin(th)])
                heading_alignment = float(np.dot(heading_vec, seg_uv))
                seg_yaw = np.arctan2(seg_uv[1], seg_uv[0])
                segment_heading_error_deg = float(np.degrees(wrap_to_pi(seg_yaw - th)))

        if should_stop:
            qcar.write(0, 0)  # Hard Stop
            if NAV_DEBUG and (
                current_time - last_nav_debug_print_time >= NAV_DEBUG_INTERVAL_S
            ):
                print(
                    f"[NavDebug] STOP | pos=({x:.3f},{y:.3f}) th={np.degrees(th):.1f}deg "
                    f"v={v:.3f} wpi={steer_ctrl.wpi}/{steer_ctrl.N-1} "
                    f"herr={segment_heading_error_deg:.1f}deg align={heading_alignment:.2f} "
                    f"reasons={sorted(set(stop_reasons)) if stop_reasons else ['unspecified']}"
                )
                last_nav_debug_print_time = current_time
        else:
            p_front = np.array([x, y]) + np.array([np.cos(th), np.sin(th)]) * 0.2
            target_speed = V_REF
            if cone_avoid_active:
                target_speed = min(target_speed, CONE_AVOID_TARGET_SPEED)
            thr = speed_ctrl.update(v, target_speed, dt)
            if cone_avoid_active:
                str_ang = cone_avoid_steer
            else:
                str_ang = steer_ctrl.update(p_front, th, v)
            qcar.write(thr, str_ang)

            if NAV_DEBUG:
                if steer_ctrl.wpi != last_debug_wpi:
                    print(
                        f"[NavDebug] SEGMENT ADVANCE | {last_debug_wpi} -> {steer_ctrl.wpi} "
                        f"at pos=({x:.3f},{y:.3f})"
                    )
                    last_debug_wpi = int(steer_ctrl.wpi)

                if current_time - last_nav_debug_print_time >= NAV_DEBUG_INTERVAL_S:
                    print(
                        f"[NavDebug] GO | pos=({x:.3f},{y:.3f}) th={np.degrees(th):.1f}deg "
                        f"v={v:.3f}->{target_speed:.3f} thr={thr:.3f} steer={np.degrees(str_ang):.1f}deg "
                        f"wpi={steer_ctrl.wpi}/{steer_ctrl.N-1} herr={segment_heading_error_deg:.1f}deg "
                        f"align={heading_alignment:.2f}"
                    )
                    last_nav_debug_print_time = current_time

            # Stop when at the last waypoint of the truncated path
            if steer_ctrl.wpi >= steer_ctrl.N - 2:
                print("Reached target waypoint on path.")
                qcar.write(0, 0)
                break

            time.sleep(dt)


def traffic_light_logic(trafficLight1, trafficLight2, trafficLight3, trafficLight4):
    intersection1Flag = 0
    while True:
        if intersection1Flag == 0:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_GREEN)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_GREEN)
        elif intersection1Flag == 1:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
        elif intersection1Flag == 2:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_GREEN)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_GREEN)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_RED)
        elif intersection1Flag == 3:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_RED)

        intersection1Flag = (intersection1Flag + 1) % 4
        time.sleep(5)


def collect_roadmap_waypoints(roadmap, fallback_step=0.05):
    """Collect all 2D waypoints from roadmap edges into a single (N, 2) array.

    If an edge has no waypoints, fall back to straight-line samples between nodes.
    """
    points = []
    fallback_edges = 0

    for edge in roadmap.edges:
        if edge.waypoints is None or edge.waypoints.size == 0:
            p0 = edge.fromNode.pose[:2, 0].astype(float)
            p1 = edge.toNode.pose[:2, 0].astype(float)
            dist = float(np.linalg.norm(p1 - p0))
            if dist > 0:
                samples = max(int(math.ceil(dist / fallback_step)) + 1, 2)
                t = np.linspace(0.0, 1.0, samples)
                wp = (p0[None, :] * (1.0 - t[:, None])) + (p1[None, :] * t[:, None])
                points.append(wp)
                fallback_edges += 1
            continue

        wp = edge.waypoints[:2, :].T
        points.append(wp)

    if fallback_edges > 0:
        print(
            f"[Viz] {fallback_edges} edges had no waypoints. Using straight-line samples for validation/visualization."
        )

    if not points:
        return np.empty((0, 2))

    return np.vstack(points)


def get_roadmap_waypoints():
    """Return cached roadmap waypoints, creating a roadmap if needed."""
    global ROADMAP_WAYPOINTS
    if ROADMAP_WAYPOINTS is None:
        roadmap = CustomRoadMap()
        ROADMAP_WAYPOINTS = collect_roadmap_waypoints(roadmap)
    return ROADMAP_WAYPOINTS


def find_edge_for_coordinate(target_coords, roadmap):
    """Snap a coordinate to the closest roadmap edge using waypoint proximity."""
    best_edge = None
    best_dist = float("inf")
    best_idx = None
    best_count = None
    target = np.array(target_coords[:2], dtype=float)

    for edge in roadmap.edges:
        if edge.waypoints is None or edge.waypoints.size == 0:
            continue

        wp = edge.waypoints[:2, :].T
        deltas = wp - target
        dists = np.hypot(deltas[:, 0], deltas[:, 1])
        min_idx = int(np.argmin(dists))
        min_dist = float(dists[min_idx])
        if min_dist < best_dist:
            best_dist = min_dist
            best_edge = edge
            best_idx = min_idx
            best_count = int(wp.shape[0])

    if best_edge is None:
        return None, None, None, None, None

    u = roadmap.nodes.index(best_edge.fromNode)
    v = roadmap.nodes.index(best_edge.toNode)
    return u, v, best_dist, best_idx, best_count


def is_point_in_waypoint_box(point, waypoints, half_size=VALID_WAYPOINT_BOX_HALF_SIZE):
    """Check if point is within an axis-aligned square (half_size) of any waypoint."""
    if waypoints is None or waypoints.size == 0:
        return True, 0.0

    dx = np.abs(waypoints[:, 0] - point[0])
    dy = np.abs(waypoints[:, 1] - point[1])
    linf_dist = np.maximum(dx, dy)
    min_linf = float(np.min(linf_dist))
    return min_linf <= half_size, min_linf


def pump_matplotlib_events():
    """Keep matplotlib windows responsive without blocking the simulation."""
    if MATPLOTLIB is None:
        return

    try:
        MATPLOTLIB.pause(0.001)
    except Exception:
        pass


def visualize_valid_waypoint_area(waypoints, half_size=VALID_WAYPOINT_BOX_HALF_SIZE):
    """Visualize valid square regions around each waypoint using matplotlib."""
    global VALID_AREA_VISUALIZED, MATPLOTLIB, MATPLOTLIB_FIGURE
    if VALID_AREA_VISUALIZED:
        return

    if waypoints is None or waypoints.size == 0:
        print("[Viz] No waypoint data available for visualization.")
        VALID_AREA_VISUALIZED = True
        return

    try:
        import matplotlib.pyplot as plt

        MATPLOTLIB = plt
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle, Patch

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(
            waypoints[:, 0],
            waypoints[:, 1],
            s=5,
            c="black",
            alpha=0.6,
            label="Waypoints",
        )

        rectangles = [
            Rectangle(
                (x - half_size, y - half_size),
                2 * half_size,
                2 * half_size,
            )
            for x, y in waypoints
        ]
        patch_collection = PatchCollection(
            rectangles,
            facecolor="tab:green",
            edgecolor="none",
            alpha=0.2,
        )
        ax.add_collection(patch_collection)

        proxy = Patch(
            facecolor="tab:green", alpha=0.2, label=f"Valid area (±{half_size}m)"
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("Valid Coordinate Area Around Waypoints")
        ax.legend(handles=[ax.collections[0], proxy], loc="upper right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
        MATPLOTLIB_FIGURE = fig
        VALID_AREA_VISUALIZED = True
    except Exception as exc:
        print(f"[Viz] Unable to show visualization ({exc}).")
        VALID_AREA_VISUALIZED = True


def get_valid_coordinate(prompt, default_coords):
    """
    Helper function to get a single coordinate pair.
    Repeats until valid input is given.
    """
    while True:
        try:
            user_in = input(prompt)

            if user_in == "":
                coords = default_coords
            else:
                # Split, map to float, and take only the first 2 values
                coords = list(map(float, user_in.split(",")[:2]))

                # Check if we actually got 2 values (in case user entered just "1")
                if len(coords) < 2:
                    print("Error: You must provide at least two numbers (x,y).")
                    continue

            waypoints = get_roadmap_waypoints()
            is_valid, min_linf = is_point_in_waypoint_box(coords, waypoints)
            if not is_valid:
                print(
                    f"Invalid: point must be within a ±{VALID_WAYPOINT_BOX_HALF_SIZE}m square of a waypoint. "
                    f"Closest square distance is {min_linf:.3f}m."
                )
                continue

            if is_point_in_crosswalk(coords):
                print("Invalid: pickup/dropoff cannot be placed on a crosswalk.")
                continue

            return coords[0], coords[1]

        except ValueError:
            print(
                "Invalid format. Please use x,y format with numbers (e.g., 0.5, 4.2)."
            )


def is_point_in_crosswalk(point):
    x, y = float(point[0]), float(point[1])
    for min_x, max_x, min_y, max_y in CROSSWALK_RECTS:
        if min_x <= x <= max_x and min_y <= y <= max_y:
            return True
    return False


def get_coordinates_input():
    # 1. Get Pickup (Loops here until valid)
    px, py = get_valid_coordinate(
        "Enter Pickup coordinates as x,y (e.g., 0.125, 4.395)[Enter for default]: ",
        (0.125, 4.395),
    )

    # 2. Get Dropoff (Only runs after Pickup is valid)
    dx, dy = get_valid_coordinate(
        "Enter Dropoff coordinates as x,y (e.g., -0.905, 0.800)[Enter for default]: ",
        (-0.905, 0.8),
    )

    return [px, py], [dx, dy]


def get_pedestrians_enabled():
    while True:
        user_in = (
            input("Enable pedestrian? (y/n) [Enter for default n]: ").strip().lower()
        )

        if user_in in ("", "n", "no"):
            return False
        if user_in in ("y", "yes"):
            return True

        print("Invalid input. Enter y or n.")


def get_cone_enabled():
    while True:
        user_in = (
            input("Enable traffic cone? (y/n) [Enter for default n]: ")
            .strip()
            .lower()
        )

        if user_in in ("y", "yes"):
            return True
        if user_in in ("","n", "no"):
            return False

        print("Invalid input. Enter y or n.")


def resolve_steering_k_for_speed(speed):
    if speed == 1.0:
        return 0.4
    elif speed == 1.25:
        return 0.3
    else:
        return 0.2
    # return 0.1


def get_speed_selection():
    while True:
        user_in = input("Select speed 1, 1.25, or 1.5 [Enter for default 1]: ").strip()

        if user_in == "":
            speed = BASE_SPEED
        else:
            try:
                speed = float(user_in)
            except ValueError:
                print("Invalid speed. Enter 1, 1.25, or 1.5.")
                continue

        matched = None
        for option in SPEED_OPTIONS:
            if abs(speed - option) < 1e-6:
                matched = option
                break

        if matched is None:
            print("Invalid speed. Enter 1, 1.25, or 1.5.")
            continue

        steering_k = resolve_steering_k_for_speed(matched)
        return matched, steering_k


def input_thread_worker():
    """Worker function to handle blocking input in a separate thread."""
    global V_REF, STEERING_K
    # Reset ready state
    input_data["ready"] = False

    # Call the existing input function
    p, d = get_coordinates_input()

    selected_speed, steering_k = get_speed_selection()
    V_REF = selected_speed
    STEERING_K = steering_k

    # Store results
    input_data["pickup"] = p
    input_data["dropoff"] = d
    input_data["speed"] = selected_speed
    input_data["steering_k"] = steering_k
    input_data["ready"] = True


def pedestrian_input_thread_worker():
    """One-time worker to set pedestrian enable flag before first mission input."""
    global ENABLE_PEDESTRIANS
    ENABLE_PEDESTRIANS = get_pedestrians_enabled()
    input_data["pedestrians_configured"] = True


def cone_input_thread_worker():
    """One-time worker to set cone enable flag before world setup."""
    global ENABLE_CONE
    ENABLE_CONE = get_cone_enabled()
    input_data["cone_configured"] = True


def main():
    LOCALIZATION_STOP_EVENT.clear()
    os.system("cls")
    qlabs = QuanserInteractiveLabs()
    print("Connecting to QLabs...")
    try:
        qlabs.open("localhost")
        print("Connected to QLabs")
    except:
        print("Unable to connect to QLabs")
        quit()

    qlabs.destroy_all_spawned_actors()
    QLabsRealTime().terminate_all_real_time_models()

    if not input_data["pedestrians_configured"]:
        ped_thread = threading.Thread(target=pedestrian_input_thread_worker)
        ped_thread.start()
        ped_thread.join()

    if not input_data["cone_configured"]:
        cone_thread = threading.Thread(target=cone_input_thread_worker)
        cone_thread.start()
        cone_thread.join()

    car_actor = setup(
        qlabs=qlabs,
        initialPosition=[-1.205, -0.83, 0.005],
        initialOrientation=[0, 0, -44.7],
    )

    if ENABLE_PEDESTRIANS:
        PED_1_START = [-0.552, 1.339, 0.005]
        PED_1_END = [-0.552, 0.527, 0.005]
        PED_2_START = [-0.302, 0.346, 0.006]
        PED_2_END = [0.579, 0.346, 0.006]
        PED_3_START = [-0.397, 1.581, 0.006]
        PED_3_END = [0.571, 1.581, 0.006]
        PED_4_START = [0.757, 1.444, 0.006]
        PED_4_END = [0.757, 0.454, 0.006]
        PED_5_START = [1.446, 1.411, 0.006]
        PED_5_END = [1.446, 0.472, 0.006]
        PED_6_START = [-2.215, 0.216, 0.006]
        PED_6_END = [-1.387, 0.216, 0.006]

        # person5 = QLabsPerson(qlabs)
        # person5.spawn_id(
        #     actorNumber=104,
        #     location=PED_5_START,
        #     rotation=[0, 0, 0],
        #     scale=[0.1, 0.1, 0.1],
        #     configuration=9,
        #     waitForConfirmation=True,
        # )
        # person5.enable_collsion(enable=True, waitForConfirmation=True)
        # person5.add_collision_filter(161, waitForConfirmation=True)
        person6 = QLabsPerson(qlabs)
        person6.spawn_id(
            actorNumber=105,
            location=PED_6_START,
            rotation=[0, 0, 0],
            scale=[0.1, 0.1, 0.1],
            configuration=9,
            waitForConfirmation=True,
        )
        person6.enable_collision(enable=True, waitForConfirmation=True)
        person6.add_collision_filter(161, waitForConfirmation=True)
        # ped_5_thread = threading.Thread(
        #     target=pedestrian_patrol,
        #     args=(person5, PED_5_START, PED_5_END, 0.1),
        #     daemon=True,
        # )
        # ped_5_thread.start()
        ped_6_thread = threading.Thread(
            target=pedestrian_patrol,
            args=(person6, PED_6_START, PED_6_END, 0.1),
            daemon=True,
        )
        ped_6_thread.start()
        print("Pedestrian thread started.")

    # Traffic Lights setup
    trafficLight1 = QLabsTrafficLight(qlabs)
    trafficLight2 = QLabsTrafficLight(qlabs)
    trafficLight3 = QLabsTrafficLight(qlabs)
    trafficLight4 = QLabsTrafficLight(qlabs)

    trafficLight1.spawn_id_degrees(
        actorNumber=1,
        location=[0.6, 1.55, 0.006],
        rotation=[0, 0, 0],
        scale=[0.1, 0.1, 0.1],
        configuration=0,
        waitForConfirmation=False,
    )
    trafficLight2.spawn_id_degrees(
        actorNumber=2,
        location=[-0.6, 1.28, 0.006],
        rotation=[0, 0, 90],
        scale=[0.1, 0.1, 0.1],
        configuration=0,
        waitForConfirmation=False,
    )
    trafficLight3.spawn_id_degrees(
        actorNumber=3,
        location=[-0.37, 0.3, 0.006],
        rotation=[0, 0, 180],
        scale=[0.1, 0.1, 0.1],
        configuration=0,
        waitForConfirmation=False,
    )
    trafficLight4.spawn_id_degrees(
        actorNumber=4,
        location=[0.75, 0.48, 0.006],
        rotation=[0, 0, -90],
        scale=[0.1, 0.1, 0.1],
        configuration=0,
        waitForConfirmation=False,
    )

    print("Starting Traffic Light Sequence")
    tl_thread = threading.Thread(
        target=traffic_light_logic,
        args=(trafficLight1, trafficLight2, trafficLight3, trafficLight4),
        daemon=True,
    )
    tl_thread.start()

    speed_ctrl = SpeedController()
    qcar = QCar(readMode=1, frequency=CONTROLLER_RATE)
    gps = QCarGPS(initialPose=INITIAL_ESTIMATE_POSE)
    ekf = QCarEKF(x_0=INITIAL_ESTIMATE_POSE)
    camera = QCarCameras(frameWidth=820, frameHeight=820, frameRate=30, enableLeft=True)

    city_graph = CityGraph()
    roadmap_for_snapping = CustomRoadMap()
    dt = 1.0 / CONTROLLER_RATE
    localization_thread = None
    if SHOW_LOCALIZATION_WINDOW:
        _load_map_base_image()
        publish_localization_pose(
            INITIAL_ESTIMATE_POSE[0],
            INITIAL_ESTIMATE_POSE[1],
            INITIAL_ESTIMATE_POSE[2],
            moving=True,
        )
        localization_thread = threading.Thread(
            target=localization_window_worker, daemon=True
        )
        localization_thread.start()
    if DRAW_ALL_ROADS:
        print("Drawing road network overlay...")
        draw_all_roads(qlabs, roadmap_for_snapping, PATH_SAMPLE_STEP, PATH_Z)
    # croppedRGB = camera.csiLeft.imageData[500:800, :]
    # hsvBuf = cv2.cvtColor(croppedRGB, cv2.COLOR_BGR2HSV)
    # yellow_bin = ImageProcessing.binary_thresholding(
    #     hsvBuf, np.array([0, 0, 200]), np.array([45, 255, 255])
    # )

    # # Detect White
    # white_bin = ImageProcessing.binary_thresholding(
    #     hsvBuf, np.array([0, 0, 200]), np.array([180, 50, 255])
    # )

    # # Combine them so the car sees both types of lines
    # binaryImage = cv2.bitwise_or(yellow_bin, white_bin)
    # cv2.imshow("Combined Lane Detection", binaryImage)
    # cv2.waitKey(1)

    # We don't need 'current_node' variable anymore because we always reset to 10.
    perception_queue = multiprocessing.Queue()
    actor_id = 0  # Assuming car actor ID is 1

    # Create the process
    p_proc = multiprocessing.Process(
        target=run_perception,
        args=(
            perception_queue,
            actor_id,
        ),
    )
    p_proc.start()

    # Give it a second to warm up
    time.sleep(2)

    with qcar, gps, camera:
        cam_thread = threading.Thread(
            target=camera_thread_worker, args=(camera,), daemon=True
        )
        cam_thread.start()
        while True:
            print("\n--- NEW MISSION ---")

            # Start the input thread
            input_thread = threading.Thread(target=input_thread_worker)
            input_thread.start()

            print("Waiting for coordinates input (Car Idling at Hub)...")
            car_actor.set_led_strip_uniform(MAGENTA)

            # Indefinite Keep-Alive Loop until input is ready
            while not input_data["ready"]:
                qcar.read()

                if gps.readGPS():
                    y_gps = np.array(
                        [gps.position[0], gps.position[1], gps.orientation[2]]
                    )
                    ekf.update([qcar.motorTach, 0], dt, y_gps, qcar.gyroscope[2])
                else:
                    ekf.update([qcar.motorTach, 0], dt, None, qcar.gyroscope[2])

                publish_localization_pose_if_moving(
                    ekf.x_hat[0, 0],
                    ekf.x_hat[1, 0],
                    ekf.x_hat[2, 0],
                    speed=qcar.motorTach,
                )

                # Keep car stationary
                qcar.write(0, 0)
                time.sleep(dt)

            # Join thread (clean up) and retrieve data
            input_thread.join()
            pickup_coords = input_data["pickup"]
            dropoff_coords = input_data["dropoff"]

            # 2. Plan Routes
            print("Planning routes...")

            # Helper function to decide target node
            # Helper function to decide target node
            # Helper function to decide target node
            def get_optimal_path(start_node, target_coords, graph):
                u, v, _, _, _ = find_edge_for_coordinate(
                    target_coords, roadmap_for_snapping
                )
                if u is None or v is None:
                    u, v = graph.get_closest_edge(target_coords[0], target_coords[1])

                # 1. ALWAYS route to u, then append v.
                # This ensures the car enters the correct lane and aims towards v,
                # regardless of where exactly on the line the coordinate is.
                path = graph.find_shortest_path(start_node, u)
                if path:
                    path.append(v)

                # 2. Next leg should continue forward along this edge.
                next_start_node = v
                edge_prefix = [u, v]

                return path, next_start_node, edge_prefix

            def prepend_edge_prefix(path, prefix):
                if not path or not prefix:
                    return path

                merged = list(prefix)
                if merged[-1] == path[0]:
                    merged.extend(path[1:])
                else:
                    merged.extend(path)
                return merged

            # --- Calculate Paths using new logic ---

            # 1. Path to Pickup (Start at 10)
            path_to_pickup, last_node, pickup_prefix = get_optimal_path(
                10, pickup_coords, city_graph
            )
            if not path_to_pickup:
                print("Error: No path to pickup.")
                continue

            # 2. Path to Dropoff (Start at last node of pickup path)
            path_to_dropoff, last_node, dropoff_prefix = get_optimal_path(
                last_node, dropoff_coords, city_graph
            )
            if not path_to_dropoff:
                print("Error: No path to dropoff.")
                continue

            path_to_dropoff = prepend_edge_prefix(path_to_dropoff, pickup_prefix)

            # 3. Path to Hub (Start at last node of dropoff path)
            # Hub is fixed at Node 10, so we can stick to standard logic or use the helper
            hub_start, hub_end = city_graph.get_closest_edge(
                TAXI_HUB_POS[0], TAXI_HUB_POS[1]
            )
            path_to_hub = city_graph.find_shortest_path(last_node, hub_start)
            if path_to_hub:
                path_to_hub.append(hub_end)
            else:
                print("Error: No path to hub.")
                continue

            path_to_hub = prepend_edge_prefix(path_to_hub, dropoff_prefix)

            print(
                f"Routes Planned:\n Pickup Path: {path_to_pickup}\n Dropoff Path: {path_to_dropoff}\n Hub Path: {path_to_hub}"
            )

            # ---------------- EXECUTE MISSION ----------------

            print("Status: Awaiting Mission Start (Magenta)")

            wait_keep_alive(qcar, gps, ekf, 2)

            print(f"Status: Moving to Pickup (Green) via {path_to_pickup}")
            car_actor.set_led_strip_uniform(GREEN)
            drive_to_target_hybrid(
                qcar,
                gps,
                ekf,
                path_to_pickup,
                pickup_coords,
                speed_ctrl,
                car_actor,
                perception_queue,
            )

            print("Status: Passenger Pickup (Blue)")
            car_actor.set_led_strip_uniform(BLUE)
            wait_keep_alive(qcar, gps, ekf, 5)

            print(f"Status: Moving to Drop-off (BLUE) via {path_to_dropoff}")
            drive_to_target_hybrid(
                qcar,
                gps,
                ekf,
                path_to_dropoff,
                dropoff_coords,
                speed_ctrl,
                car_actor,
                perception_queue,
            )

            print("Status: Passenger Drop-off (Orange)")
            car_actor.set_led_strip_uniform(ORANGE)
            wait_keep_alive(qcar, gps, ekf, 5)

            print(f"Status: Returning to Hub via {path_to_hub}")
            drive_to_target_hybrid(
                qcar,
                gps,
                ekf,
                path_to_hub,
                TAXI_HUB_POS[:2],
                speed_ctrl,
                car_actor,
                perception_queue,
            )

            car_actor.set_led_strip_uniform(MAGENTA)
            print("Status: Aligning to Start Pose")
            drive_to_start_pose(
                qcar,
                gps,
                ekf,
                speed_ctrl,
                car_actor,
                STARTING_POSITION,
                STARTING_ORIENTATION_DEG[2],
            )
            print("Mission Complete. Waiting at Hub.")

            # Note: We no longer update 'current_node' here.
            # The next loop will automatically start from Node 10 again.


def setup(
    qlabs, initialPosition=[-1.205, -0.83, 0.005], initialOrientation=[0, 0, -44.7]
):
    os.system("cls")
    qlabs = QuanserInteractiveLabs()
    print("Connecting to QLabs...")
    try:
        qlabs.open("localhost")
        print("Connected to QLabs")
    except:
        print("Unable to connect to QLabs")
        quit()

    qlabs.destroy_all_spawned_actors()
    QLabsRealTime().terminate_all_real_time_models()

    hSystem = QLabsSystem(qlabs)
    hSystem.set_title_string(
        "ACC Self Driving Car Competition", waitForConfirmation=True
    )

    x_offset = 0.13
    y_offset = 1.67
    hFloor = QLabsQCarFlooring(qlabs)
    hFloor.spawn_degrees([x_offset, y_offset, 0.001], rotation=[0, 0, -90])

    hWall = QLabsWalls(qlabs)
    hWall.set_enable_dynamics(False)
    for y in range(5):
        hWall.spawn_degrees(
            location=[-2.4 + x_offset, (-y * 1.0) + 2.55 + y_offset, 0.001],
            rotation=[0, 0, 0],
        )
    for x in range(5):
        hWall.spawn_degrees(
            location=[-1.9 + x + x_offset, 3.05 + y_offset, 0.001], rotation=[0, 0, 90]
        )
    for y in range(6):
        hWall.spawn_degrees(
            location=[2.4 + x_offset, (-y * 1.0) + 2.55 + y_offset, 0.001],
            rotation=[0, 0, 0],
        )
    for x in range(4):
        hWall.spawn_degrees(
            location=[-0.9 + x + x_offset, -3.05 + y_offset, 0.001], rotation=[0, 0, 90]
        )
    hWall.spawn_degrees(
        location=[-2.03 + x_offset, -2.275 + y_offset, 0.001], rotation=[0, 0, 48]
    )
    hWall.spawn_degrees(
        location=[-1.575 + x_offset, -2.7 + y_offset, 0.001], rotation=[0, 0, 48]
    )

    car2 = QLabsQCar2(qlabs)
    car2.spawn_id(
        actorNumber=0,
        location=initialPosition,
        rotation=initialOrientation,
        scale=[0.1, 0.1, 0.1],
        configuration=0,
        waitForConfirmation=True,
    )

    camera1Loc = [0.15, 1.7, 5]
    camera1Rot = [0, 90, 0]
    camera1 = QLabsFreeCamera(qlabs)
    camera1.spawn_degrees(location=camera1Loc, rotation=camera1Rot)

    camera2Loc = [-0.36 + x_offset, -3.691 + y_offset, 2.652]
    camera2Rot = [0, 47, 90]
    camera2 = QLabsFreeCamera(qlabs)
    camera2.spawn_degrees(location=camera2Loc, rotation=camera2Rot)
    camera2.possess()

    myStopSign = QLabsStopSign(qlabs)
    myStopSign.spawn_degrees(
        location=[-1.5, 3.6, 0.006],
        rotation=[0, 0, -35],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myStopSign.spawn_degrees(
        location=[-1.5, 2.2, 0.006],
        rotation=[0, 0, 35],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myStopSign.spawn_degrees(
        location=[2.410, 0.206, 0.006],
        rotation=[0, 0, -90],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myStopSign.spawn_degrees(
        location=[1.766, 1.697, 0.006],
        rotation=[0, 0, 90],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )

    myRoundaboutSign = QLabsRoundaboutSign(qlabs)
    myRoundaboutSign.spawn_degrees(
        location=[2.392, 2.522, 0.006],
        rotation=[0, 0, -90],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myRoundaboutSign.spawn_degrees(
        location=[0.698, 2.483, 0.006],
        rotation=[0, 0, -145],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myRoundaboutSign.spawn_degrees(
        location=[0.007, 3.973, 0.006],
        rotation=[0, 0, 135],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )

    myYieldSign = QLabsYieldSign(qlabs)
    myYieldSign.spawn_degrees(
        location=[0.0, -1.3, 0.006],
        rotation=[0, 0, -180],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myYieldSign.spawn_degrees(
        location=[2.4, 3.2, 0.006],
        rotation=[0, 0, -90],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myYieldSign.spawn_degrees(
        location=[1.1, 2.8, 0.006],
        rotation=[0, 0, -145],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )
    myYieldSign.spawn_degrees(
        location=[0.49, 3.8, 0.006],
        rotation=[0, 0, 135],
        scale=[0.1, 0.1, 0.1],
        waitForConfirmation=False,
    )

    myCrossWalk = QLabsCrosswalk(qlabs)
    myCrossWalk.spawn_degrees(
        location=[-2 + x_offset, -1.475 + y_offset, 0.01],
        rotation=[0, 0, 0],
        scale=[0.1, 0.1, 0.075],
        configuration=0,
    )
    myCrossWalk.spawn_degrees(
        location=[-0.5, 0.95, 0.006],
        rotation=[0, 0, 90],
        scale=[0.1, 0.1, 0.075],
        configuration=0,
    )
    myCrossWalk.spawn_degrees(
        location=[0.15, 0.32, 0.006],
        rotation=[0, 0, 0],
        scale=[0.1, 0.1, 0.075],
        configuration=0,
    )
    myCrossWalk.spawn_degrees(
        location=[0.75, 0.95, 0.006],
        rotation=[0, 0, 90],
        scale=[0.1, 0.1, 0.075],
        configuration=0,
    )
    myCrossWalk.spawn_degrees(
        location=[0.13, 1.57, 0.006],
        rotation=[0, 0, 0],
        scale=[0.1, 0.1, 0.075],
        configuration=0,
    )
    myCrossWalk.spawn_degrees(
        location=[1.45, 0.95, 0.006],
        rotation=[0, 0, 90],
        scale=[0.1, 0.1, 0.075],
        configuration=0,
    )

    mySpline = QLabsBasicShape(qlabs)
    mySpline.spawn_degrees(
        location=[2.21, 0.2, 0.006],
        rotation=[0, 0, 0],
        scale=[0.27, 0.02, 0.001],
        waitForConfirmation=False,
    )
    mySpline.spawn_degrees(
        location=[1.951, 1.68, 0.006],
        rotation=[0, 0, 0],
        scale=[0.27, 0.02, 0.001],
        waitForConfirmation=False,
    )
    mySpline.spawn_degrees(
        location=[-0.05, -1.02, 0.006],
        rotation=[0, 0, 90],
        scale=[0.38, 0.02, 0.001],
        waitForConfirmation=False,
    )

    if ENABLE_CONE:
        trafficCone = QLabsTrafficCone(qlabs)
        trafficCone.spawn_id_degrees(
            actorNumber=200,
            location=[-1.962, 2.602, 0.006],
            rotation=[0, 0, 0],
            scale=[0.3, 0.3, 0.3],
            configuration=0,
            waitForConfirmation=False,
        )

    rtModel = os.path.normpath(
        os.path.join(os.environ["RTMODELS_DIR"], "QCar2/QCar2_Workspace_studio")
    )
    QLabsRealTime().start_real_time_model(rtModel)
    return car2


def terminate():
    rtModel = os.path.normpath(
        os.path.join(os.environ["RTMODELS_DIR"], "QCar2/QCar2_Workspace_studio")
    )
    QLabsRealTime().terminate_real_time_model(rtModel)


if __name__ == "__main__":
    try:
        main()
    finally:
        LOCALIZATION_STOP_EVENT.set()
