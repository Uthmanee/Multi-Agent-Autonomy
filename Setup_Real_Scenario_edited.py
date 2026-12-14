"""
End-to-End Multi-Vehicle (2-QCar 2) Autonomous Driving System.

Extends the ACC 2026 single-vehicle digital twin stack using Quanser's
MultiAgent / readRobots() multi-vehicle architecture (from Multi Vehicle Control):
  - Spawns and controls two independent 1:10 scale QCar 2 digital twins
    (QC2_0 at Node 10 / SW Taxi Hub and QC2_1 at Node 4 / East lane).
  - Accepts pickup and dropoff coordinate pairs for two passengers.
  - Dynamically assigns each passenger to the closest available QCar
    (optimal 1-to-1 matching minimizing total pickup distance).
  - Runs independent per-car perception (YOLO traffic lights, stop/yield signs,
    pedestrians, traffic cones), EKF localization, route following (Stanley + PI),
    and inter-vehicle (V2V) collision avoidance concurrently.
"""

# region: package imports
import math
import os
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np
from hal.content.qcar_functions import QCarEKF
from hal.utilities.image_processing import ImageProcessing
from pal.products.qcar import IS_PHYSICAL_QCAR, QCar, QCarGPS
from pal.utilities.math import wrap_to_pi
from qvl.basic_shape import QLabsBasicShape
from qvl.crosswalk import QLabsCrosswalk
from qvl.free_camera import QLabsFreeCamera
from qvl.multi_agent import MultiAgent, readRobots
from qvl.person import QLabsPerson
from qvl.qcar_flooring import QLabsQCarFlooring
from qvl.qlabs import QuanserInteractiveLabs
from qvl.real_time import QLabsRealTime
from qvl.roundabout_sign import QLabsRoundaboutSign
from qvl.stop_sign import QLabsStopSign
from qvl.system import QLabsSystem
from qvl.traffic_cone import QLabsTrafficCone
from qvl.traffic_light import QLabsTrafficLight
from qvl.walls import QLabsWalls
from qvl.yield_sign import QLabsYieldSign

import perception_module_edited as perception_mod
from custom_roadmap import CustomRoadMap
from multi_vehicle_routing import (
    CROSSWALK_RECTS,
    NODE_COORDS,
    VALID_WAYPOINT_BOX_HALF_SIZE,
    CityGraph,
    assign_passengers_to_vehicles,
    build_truncated_waypoints,
    evaluate_v2v_yield,
    find_edge_for_coordinate,
    is_point_in_crosswalk,
    is_point_in_waypoint_box,
    plan_full_vehicle_mission,
)
from perception_module_edited import load_yolo_model, run_perception

# endregion

# --- CONFIGURATION ---
BASE_SPEED = 1.0
SPEED_OPTIONS = [1.0, 1.25, 1.5]
BASE_STEERING_K = 0.4
CONTROLLER_RATE = 100
REANCHOR_LOOKAHEAD_WPS = 120
RT_MODEL_BOOT_DELAY_S = 5.0  # Matches Multi Vehicle Control/run.bat TIMEOUT /T 5

# Assignment & mission configuration
# "route" = actual directed navigable waypoint distance (recommended for one-way map)
# "euclidean" = straight-line distance between car position and pickup coordinate
ASSIGNMENT_DISTANCE_METRIC = "route"
RETURN_TO_HUB = True
HOME_SNAP_RADIUS_M = 0.65
ENABLE_PERCEPTION_STOPS = True  # Stop signs, yield signs, traffic lights, pedestrians
ENABLE_V2V_COLLISION_AVOIDANCE = True
SHARE_YOLO_MODEL = True

# Default passenger coordinates (both validated within +/-0.1m of CustomRoadMap, off crosswalks)
# With Car 0 at Node 10 and Car 1 at Node 4:
#   - Passenger 1 default (0.125, 4.395) is closer to Car 1
#   - Passenger 2 default (-1.702, 2.745) is closer to Car 0
DEFAULT_PASSENGERS = [
    {"id": 1, "pickup": (0.125, 4.395), "dropoff": (-0.905, 0.800)},
    {"id": 2, "pickup": (-1.702, 2.745), "dropoff": (1.955, 2.117)},
]

# Two QCar 2 spawn & home configurations (1:10 Studio scale).
# Spawn nodes follow Multi Vehicle Control/initCars.py & vehicle_control{,2}.py:
#   - QC2_0: Node 10 (SW Taxi Hub, original single-car starting position)
#   - QC2_1: Node 4 (East northbound outer lane, scaled 1:10 from initCars.py Car 2)
VEHICLE_CONFIGS = [
    {
        "key": "QC2_0",
        "actor_number": 0,
        "name": "Car 0",
        "short_name": "C0",
        "home_node": 10,
        "home_pos": [-1.205, -0.83, 0.005],
        "home_hub_target": [-1.319, -0.485],  # TAXI_HUB_POS near Node 10
        "home_edge": (10, 2),
        "home_orientation_deg": [0.0, 0.0, -44.7],
        "scale": 0.1,
        "trail_color": (0, 255, 0),  # Green (BGR)
        "marker_color": (0, 0, 255),  # Red (BGR)
    },
    {
        "key": "QC2_1",
        "actor_number": 1,
        "name": "Car 1",
        "short_name": "C1",
        "home_node": 4,
        "home_pos": [2.1954, -0.2420, 0.005],  # Calibrated Node 4
        "home_hub_target": [2.1954, -0.2420],
        "home_edge": (2, 4),
        "home_orientation_deg": [0.0, 0.0, 90.0],
        "scale": 0.1,
        "trail_color": (255, 190, 0),  # Cyan-blue (BGR)
        "marker_color": (255, 80, 0),  # Blue (BGR)
    },
]

# Perception-driven decision thresholds (calibrated for 820x410 CSI forward view)
STOP_SIGN_MIN_WIDTH = 50
YIELD_SIGN_MIN_WIDTH = 60
STOP_SIGN_WAIT_TIME_S = 3.0
YIELD_SIGN_WAIT_TIME_S = 0.5
SIGN_REARM_TIME_S = 0.25
STALE_OBJECT_TIMEOUT = 1.5
RED_LIGHT_MIN_WIDTH = 18
RED_LIGHT_MIN_HEIGHT = 30
PEDESTRIAN_MIN_WIDTH_FOR_STOP = 20
PEDESTRIAN_X_MIN = 100
PEDESTRIAN_X_MAX = 450
PED_CLEAR_TIME_S = 1.0
PED_MIN_STOP_TIME_S = 0.5
CAMERA_FRAME_WIDTH = 820
CAMERA_FRAME_HEIGHT = 410
CONE_CENTER_THIRD_MIN_X = CAMERA_FRAME_WIDTH / 3.0
CONE_CENTER_THIRD_MAX_X = 2.0 * CAMERA_FRAME_WIDTH / 3.0
CONE_AVOID_LEFT_STEER = np.deg2rad(18.0)
CONE_AVOID_RIGHT_STEER = np.deg2rad(-18.0)
CONE_AVOID_PHASE_DURATION_S = 1.5
CONE_AVOID_COOLDOWN_S = 1.0
CONE_AVOID_TARGET_SPEED = 0.6

ROADMAP_WAYPOINTS = None
ENABLE_PEDESTRIANS = False
ENABLE_CONE = False
DRAW_ALL_ROADS = False
PATH_SAMPLE_STEP = 10
PATH_Z = 0.02
NAV_DEBUG = False
NAV_DEBUG_INTERVAL_S = 0.25

# Visualization configuration (all cv2 windows run on a single dedicated thread)
SHOW_LOCALIZATION_WINDOW = True
SHOW_YOLO_WINDOWS = True
SHOW_LANE_WINDOWS = True
CAMERA_TILE_WIDTH = 640
CAMERA_TILE_HEIGHT = 320
MAP_WINDOW_NAME = "Vehicle Localization (Multi-Vehicle)"
YOLO_WINDOW_NAME = "YOLO Detection (Car 0 | Car 1)"
LANE_WINDOW_NAME = "Combined Lane Detection (Car 0 | Car 1)"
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
LOCALIZATION_TRAIL_MAX_POINTS = None
LOCALIZATION_TRAIL_MIN_PIXEL_STEP = 2
LOCALIZATION_TRAIL_MAX_PIXEL_JUMP = 35
LOCALIZATION_SPIKE_CONSECUTIVE_LIMIT = 5
LOCALIZATION_DRAW_WHEN_STOPPED = False
LOCALIZATION_STOPPED_SPEED_EPS = 0.02
LOCALIZATION_REFRESH_HZ = 20

# LED Colors [R, G, B]
MAGENTA = [1.0, 0.0, 1.0]
GREEN = [0.0, 1.0, 0.0]
BLUE = [0.0, 0.0, 1.0]
ORANGE = [1.0, 0.5, 0.0]

# Shared runtime synchronization state
STOP_EVENT = threading.Event()
MAP_BASE_IMAGE = None

# Shared V2V pose registry: actor_id -> {"x", "y", "th", "v", "status", "yielding_to", "passenger_id"}
VEHICLE_POSES_LOCK = threading.Lock()
VEHICLE_POSES = {}

# Shared display state (read exclusively by display_window_worker for thread-safe HighGUI)
DISPLAY_LOCK = threading.Lock()
DISPLAY_CAMERA_FRAMES = {}  # actor_id -> {"raw": ndarray, "annotated": ndarray}
DISPLAY_MISSION_MARKERS = []  # list of {"actor_id", "passenger_id", "pickup", "dropoff", "color"}
DISPLAY_DEBUG_EVENTS = {}  # actor_id -> threading.Event (triggered by 'l' key)


def _sig_handler(*_args):
    STOP_EVENT.set()
    perception_mod.KILL_THREAD = True


signal.signal(signal.SIGINT, _sig_handler)


# ==============================================================================
# CONTROLLERS
# ==============================================================================
class SpeedController:
    def __init__(self, kp=0.04, ki=0.15):
        self.maxThrottle = 1.0
        self.kp = kp
        self.ki = ki
        self.ei = 0.0

    def reset(self):
        self.ei = 0.0

    def update(self, v, v_ref, dt):
        e = v_ref - v
        self.ei += dt * e
        self.ei = float(np.clip(self.ei, -0.2, 0.2))
        return float(np.clip(self.kp * e + self.ki * self.ei, 0.0, self.maxThrottle))


class SteeringController:
    def __init__(self, waypoints, k=0.6, cyclic=False):
        self.maxSteeringAngle = np.pi / 6
        self.wp = waypoints
        self.N = int(waypoints.shape[1])
        self.wpi = 0
        self.k = k
        self.cyclic = cyclic
        self.p_ref = (0.0, 0.0)
        self.th_ref = 0.0

    def update(self, p, th, speed):
        if self.N < 2:
            return 0.0

        calc_speed = max(float(speed), 0.2)

        # Re-anchor only within a forward window to avoid cross-path index teleports.
        wp_points = self.wp[:2, :].T
        search_start = max(0, min(self.wpi, self.N - 1))
        search_end = min(self.N - 1, search_start + REANCHOR_LOOKAHEAD_WPS)
        local_points = wp_points[search_start : search_end + 1]
        if local_points.shape[0] > 0:
            nearest_rel = int(np.argmin(np.linalg.norm(local_points - p[:2], axis=1)))
            nearest_idx = search_start + nearest_rel
            if nearest_idx > self.wpi:
                self.wpi = min(nearest_idx, self.N - 2) if not self.cyclic else nearest_idx

        if self.cyclic:
            idx1 = int(np.mod(self.wpi, self.N - 1))
            idx2 = int(np.mod(self.wpi + 1, self.N - 1))
        else:
            idx1 = max(0, min(self.wpi, self.N - 2))
            idx2 = idx1 + 1

        wp_1 = self.wp[:2, idx1]
        wp_2 = self.wp[:2, idx2]
        v_seg = wp_2 - wp_1
        v_mag = float(np.linalg.norm(v_seg))
        v_uv = v_seg / v_mag if v_mag > 1e-9 else np.array([1.0, 0.0])
        tangent = float(np.arctan2(v_uv[1], v_uv[0]))
        s = float(np.dot(p[:2] - wp_1, v_uv))

        dist_to_next_wp = float(np.linalg.norm(p[:2] - wp_2))
        switch_threshold = min(v_mag, 1.0)

        if s >= v_mag or dist_to_next_wp < switch_threshold:
            if self.cyclic or self.wpi < self.N - 2:
                self.wpi += 1
        else:
            heading = np.array([np.cos(th), np.sin(th)])
            to_next = wp_2 - p[:2]
            if float(np.dot(heading, to_next)) < -0.1 and (
                self.cyclic or self.wpi < self.N - 2
            ):
                self.wpi += 1

        ep = wp_1 + v_uv * s
        ct = ep - p[:2]
        side_dir = wrap_to_pi(np.arctan2(ct[1], ct[0]) - tangent)
        ect = float(np.linalg.norm(ct)) * float(np.sign(side_dir))
        psi = wrap_to_pi(tangent - th)

        self.p_ref = (float(ep[0]), float(ep[1]))
        self.th_ref = tangent

        steering = psi + np.arctan2(self.k * ect, calc_speed)
        return float(
            np.clip(wrap_to_pi(steering), -self.maxSteeringAngle, self.maxSteeringAngle)
        )


# ==============================================================================
# VEHICLE AGENT STATE
# ==============================================================================
class VehicleAgent:
    """Encapsulates all configuration, ports, localization, and mission state for one QCar2."""

    def __init__(self, config, robot_info, car_actor, led_lock):
        self.config = config
        self.key = config["key"]
        self.actor_id = int(config["actor_number"])
        self.name = config["name"]
        self.short_name = config["short_name"]
        self.home_node = int(config["home_node"])
        self.home_pos = list(config["home_pos"])
        self.home_hub_target = list(config["home_hub_target"])
        self.home_edge = tuple(config["home_edge"]) if config.get("home_edge") else None
        self.home_orientation_deg = list(config["home_orientation_deg"])
        self.initial_pose = [
            float(self.home_pos[0]),
            float(self.home_pos[1]),
            float(np.deg2rad(self.home_orientation_deg[2])),
        ]
        self.trail_color = config["trail_color"]
        self.marker_color = config["marker_color"]

        self.robot_info = robot_info
        self.hil_port = int(robot_info["hilPort"])
        self.gps_port = int(robot_info["gpsPort"])
        self.lidar_ideal_port = int(robot_info["lidarIdealPort"])
        self.video_port = int(robot_info["videoPort"])

        self.car_actor = car_actor
        self.led_lock = led_lock
        self.roadmap = CustomRoadMap()
        self.perception_queue = queue.Queue(maxsize=1)
        self.debug_snapshot_event = threading.Event()
        DISPLAY_DEBUG_EVENTS[self.actor_id] = self.debug_snapshot_event

        # Mission dispatch synchronization
        self.mission_lock = threading.Lock()
        self.pending_mission = None
        self.mission_event = threading.Event()
        self.mission_done_event = threading.Event()
        self.mission_done_event.set()
        self.ready_event = threading.Event()
        self.init_error = None

        # Anchor tracking for consecutive missions (supports RETURN_TO_HUB=False too)
        self.state_lock = threading.Lock()
        self.at_home = True
        self.last_edge = None
        self.last_edge_idx = None
        self.last_next_node = self.home_node
        self.status = "INIT"
        self.assigned_passenger_id = None

        self.update_shared_pose(
            self.initial_pose[0],
            self.initial_pose[1],
            self.initial_pose[2],
            speed=0.0,
            status="INIT",
            yielding_to=None,
            passenger_id=None,
        )

    def set_led(self, color):
        if self.car_actor is None:
            return
        try:
            with self.led_lock:
                self.car_actor.set_led_strip_uniform(color, waitForConfirmation=False)
        except Exception as exc:
            print(f"[{self.name}] LED update skipped: {exc}")

    def update_shared_pose(
        self,
        x,
        y,
        th,
        speed=0.0,
        status=None,
        yielding_to=None,
        passenger_id="UNCHANGED",
    ):
        with self.state_lock:
            if status is not None:
                self.status = status
            if passenger_id != "UNCHANGED":
                self.assigned_passenger_id = passenger_id
            curr_status = self.status
            curr_pax = self.assigned_passenger_id

        with VEHICLE_POSES_LOCK:
            VEHICLE_POSES[self.actor_id] = {
                "x": float(x),
                "y": float(y),
                "th": float(th),
                "v": float(speed),
                "moving": abs(float(speed)) > LOCALIZATION_STOPPED_SPEED_EPS,
                "status": curr_status,
                "yielding_to": yielding_to,
                "passenger_id": curr_pax,
                "name": self.name,
                "short_name": self.short_name,
                "trail_color": self.trail_color,
                "marker_color": self.marker_color,
            }

    def get_routing_snapshot(self, roadmap_ref, graph):
        """Return a thread-safe snapshot of this car's live pose and graph start anchor."""
        with VEHICLE_POSES_LOCK:
            pose_info = VEHICLE_POSES.get(self.actor_id)
            if pose_info is not None:
                x, y, th = pose_info["x"], pose_info["y"], pose_info["th"]
            else:
                x, y, th = self.initial_pose

        with self.state_lock:
            at_home = self.at_home
            last_edge = self.last_edge
            last_edge_idx = self.last_edge_idx
            last_next_node = self.last_next_node

        dist_from_home = math.hypot(x - self.home_pos[0], y - self.home_pos[1])
        if at_home and dist_from_home <= HOME_SNAP_RADIUS_M:
            return {
                "id": self.actor_id,
                "name": self.name,
                "pos": (x, y),
                "th": th,
                "start_node": self.home_node,
                "current_edge": None,
                "current_edge_idx": None,
            }

        if last_edge is not None and last_next_node is not None:
            return {
                "id": self.actor_id,
                "name": self.name,
                "pos": (x, y),
                "th": th,
                "start_node": last_next_node,
                "current_edge": tuple(last_edge),
                "current_edge_idx": last_edge_idx,
            }

        u, v, _, edge_idx, _ = find_edge_for_coordinate(
            (x, y), roadmap_ref, heading_rad=th
        )
        if u is None or v is None:
            u, v = graph.get_closest_edge(x, y)
            edge_idx = None

        return {
            "id": self.actor_id,
            "name": self.name,
            "pos": (x, y),
            "th": th,
            "start_node": v,
            "current_edge": (u, v),
            "current_edge_idx": edge_idx,
        }

    def assign_mission(self, mission_dict):
        with self.mission_lock:
            self.pending_mission = mission_dict
            self.mission_done_event.clear()
            self.mission_event.set()


# ==============================================================================
# ENVIRONMENT WORKERS
# ==============================================================================
def pedestrian_patrol(person, start_location, end_location, speed, qlabs_lock):
    """Control a pedestrian walking back and forth with thread-safe QLabs calls."""
    distance = math.sqrt(
        (end_location[0] - start_location[0]) ** 2
        + (end_location[1] - start_location[1]) ** 2
        + (end_location[2] - start_location[2]) ** 2
    )
    travel_time = (distance / max(speed, 1e-3)) * 1.2

    while not STOP_EVENT.is_set():
        try:
            with qlabs_lock:
                person.move_to(
                    location=end_location, speed=speed, waitForConfirmation=True
                )
            if STOP_EVENT.wait(travel_time + 2.0):
                break

            with qlabs_lock:
                person.move_to(
                    location=start_location, speed=speed, waitForConfirmation=True
                )
            if STOP_EVENT.wait(travel_time + 2.0):
                break
        except Exception as exc:
            print(f"[Pedestrian] Patrol interrupted: {exc}")
            break


def traffic_light_logic(
    trafficLight1, trafficLight2, trafficLight3, trafficLight4, qlabs_lock
):
    intersection1_flag = 0
    while not STOP_EVENT.is_set():
        try:
            with qlabs_lock:
                if intersection1_flag == 0:
                    trafficLight1.set_color(color=QLabsTrafficLight.COLOR_RED)
                    trafficLight3.set_color(color=QLabsTrafficLight.COLOR_RED)
                    trafficLight2.set_color(color=QLabsTrafficLight.COLOR_GREEN)
                    trafficLight4.set_color(color=QLabsTrafficLight.COLOR_GREEN)
                elif intersection1_flag == 1:
                    trafficLight1.set_color(color=QLabsTrafficLight.COLOR_RED)
                    trafficLight3.set_color(color=QLabsTrafficLight.COLOR_RED)
                    trafficLight2.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
                    trafficLight4.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
                elif intersection1_flag == 2:
                    trafficLight1.set_color(color=QLabsTrafficLight.COLOR_GREEN)
                    trafficLight3.set_color(color=QLabsTrafficLight.COLOR_GREEN)
                    trafficLight2.set_color(color=QLabsTrafficLight.COLOR_RED)
                    trafficLight4.set_color(color=QLabsTrafficLight.COLOR_RED)
                elif intersection1_flag == 3:
                    trafficLight1.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
                    trafficLight3.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
                    trafficLight2.set_color(color=QLabsTrafficLight.COLOR_RED)
                    trafficLight4.set_color(color=QLabsTrafficLight.COLOR_RED)
        except Exception as exc:
            print(f"[TrafficLights] Update error: {exc}")
            break

        intersection1_flag = (intersection1_flag + 1) % 4
        if STOP_EVENT.wait(5.0):
            break


# ==============================================================================
# CENTRALIZED OPENCV VISUALIZATION (SINGLE GUI THREAD)
# ==============================================================================
def on_perception_frame(actor_id, raw_bgr, annotated_bgr):
    """Callback invoked by perception threads to publish latest frames safely."""
    with DISPLAY_LOCK:
        DISPLAY_CAMERA_FRAMES[actor_id] = {
            "raw": raw_bgr,
            "annotated": annotated_bgr,
        }


def set_display_mission_markers(markers):
    with DISPLAY_LOCK:
        DISPLAY_MISSION_MARKERS.clear()
        DISPLAY_MISSION_MARKERS.extend(markers)


def mark_display_stage_complete(actor_id, stage):
    """Independently clear a single vehicle's pickup or dropoff pin on completion."""
    with DISPLAY_LOCK:
        for marker in DISPLAY_MISSION_MARKERS:
            if marker.get("actor_id") == actor_id:
                if stage == "pickup":
                    marker["pickup_done"] = True
                elif stage == "dropoff":
                    marker["dropoff_done"] = True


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
        return image.copy(), 1.0

    scale_w = MAP_WINDOW_MAX_WIDTH / float(w)
    scale_h = MAP_WINDOW_MAX_HEIGHT / float(h)
    scale = min(scale_w, scale_h, 1.0)

    if scale >= 0.999:
        return image.copy(), 1.0

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _compute_lane_mask(raw_bgr):
    """Compute combined yellow + white binary lane mask from the lower 820x410 view."""
    h = raw_bgr.shape[0]
    crop_start = int(round(h * (350.0 / 820.0)))  # Matches original [350:820, :] crop ratio
    cropped_rgb = raw_bgr[crop_start:, :]
    hsv_buf = cv2.cvtColor(cropped_rgb, cv2.COLOR_BGR2HSV)
    yellow_bin = ImageProcessing.binary_thresholding(
        hsv_buf, np.array([0, 0, 200]), np.array([45, 255, 255])
    )
    white_bin = ImageProcessing.binary_thresholding(
        hsv_buf, np.array([0, 0, 200]), np.array([180, 50, 255])
    )
    return cv2.bitwise_or(yellow_bin, white_bin)


def _make_placeholder_tile(label, width, height, channels=3):
    if channels == 1:
        tile = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(
            tile,
            f"{label}: waiting for camera...",
            (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            200,
            2,
        )
    else:
        tile = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(
            tile,
            f"{label}: waiting for camera...",
            (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
        )
    return tile


def display_window_worker():
    """Single OpenCV thread rendering the dual-car localization map and camera tiles."""
    period = 1.0 / max(LOCALIZATION_REFRESH_HZ, 1)
    trails = {cfg["actor_number"]: [] for cfg in VEHICLE_CONFIGS}
    spike_counts = {cfg["actor_number"]: 0 for cfg in VEHICLE_CONFIGS}
    map_window_ready = False
    yolo_window_ready = False
    lane_window_ready = False
    actor_ids = [cfg["actor_number"] for cfg in VEHICLE_CONFIGS]

    while not STOP_EVENT.is_set():
        did_show = False

        if SHOW_LOCALIZATION_WINDOW:
            base = _load_map_base_image()
            if base is not None:
                frame, scale = _fit_map_for_window(base)
                h, w = frame.shape[:2]

                with VEHICLE_POSES_LOCK:
                    poses_snapshot = {k: dict(v) for k, v in VEHICLE_POSES.items()}
                with DISPLAY_LOCK:
                    markers_snapshot = [dict(m) for m in DISPLAY_MISSION_MARKERS]

                # Draw active passenger pickup/dropoff pins (cleared per car independently)
                pin_r = max(6, int(round(9 * scale)))
                for m in markers_snapshot:
                    color = m["color"]
                    pax_id = m["passenger_id"]
                    if not m.get("pickup_done", False):
                        px, py = _world_to_map_pixel(
                            m["pickup"][0], m["pickup"][1], w, h
                        )
                        cv2.circle(frame, (px, py), pin_r, color, 2)
                        cv2.putText(
                            frame,
                            f"P{pax_id}",
                            (px + pin_r + 3, py + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            2,
                        )
                    if not m.get("dropoff_done", False):
                        dx, dy = _world_to_map_pixel(
                            m["dropoff"][0], m["dropoff"][1], w, h
                        )
                        cv2.rectangle(
                            frame,
                            (dx - pin_r, dy - pin_r),
                            (dx + pin_r, dy + pin_r),
                            color,
                            2,
                        )
                        cv2.putText(
                            frame,
                            f"D{pax_id}",
                            (dx + pin_r + 3, dy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            2,
                        )

                # Draw each car's trail, position marker, and heading arrow
                legend_lines = []
                for aid in actor_ids:
                    info = poses_snapshot.get(aid)
                    if info is None:
                        continue
                    px, py = _world_to_map_pixel(info["x"], info["y"], w, h)
                    trail = trails[aid]
                    allow_append = (
                        not trail
                        or LOCALIZATION_DRAW_WHEN_STOPPED
                        or info.get("moving", False)
                    )
                    if SHOW_LOCALIZATION_TRAIL and allow_append:
                        if not trail:
                            trail.append((px, py))
                            spike_counts[aid] = 0
                        else:
                            lx, ly = trail[-1]
                            pixel_step = float(np.hypot(px - lx, py - ly))
                            if pixel_step >= LOCALIZATION_TRAIL_MIN_PIXEL_STEP:
                                is_spike = (
                                    LOCALIZATION_TRAIL_MAX_PIXEL_JUMP is not None
                                    and pixel_step > LOCALIZATION_TRAIL_MAX_PIXEL_JUMP
                                )
                                if is_spike:
                                    spike_counts[aid] += 1
                                    if (
                                        spike_counts[aid]
                                        >= LOCALIZATION_SPIKE_CONSECUTIVE_LIMIT
                                    ):
                                        trail.append((px, py))
                                        spike_counts[aid] = 0
                                else:
                                    trail.append((px, py))
                                    spike_counts[aid] = 0

                        if (
                            LOCALIZATION_TRAIL_MAX_POINTS is not None
                            and len(trail) > LOCALIZATION_TRAIL_MAX_POINTS
                        ):
                            trails[aid] = trail[-LOCALIZATION_TRAIL_MAX_POINTS:]
                            trail = trails[aid]

                    if SHOW_LOCALIZATION_TRAIL and len(trail) >= 2:
                        pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(
                            frame,
                            [pts],
                            False,
                            info["trail_color"],
                            max(1, int(round(2 * scale))),
                        )

                    dot_radius = max(5, int(round(8 * scale)))
                    cv2.circle(frame, (px, py), dot_radius, info["marker_color"], -1)
                    cv2.circle(frame, (px, py), dot_radius, (255, 255, 255), 1)
                    heading_len = max(14, int(round(22 * scale)))
                    heading_thick = max(1, int(round(2 * scale)))
                    th = info["th"]
                    hx = int(round(px + heading_len * np.cos(th)))
                    hy = int(round(py - heading_len * np.sin(th)))
                    cv2.arrowedLine(
                        frame,
                        (px, py),
                        (hx, hy),
                        (0, 255, 255),
                        heading_thick,
                        tipLength=0.35,
                    )
                    cv2.putText(
                        frame,
                        info["short_name"],
                        (px + dot_radius + 3, py - dot_radius),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )
                    pax_tag = (
                        f"->P{info['passenger_id']}"
                        if info["passenger_id"] is not None
                        else ""
                    )
                    legend_lines.append(
                        (
                            f"{info['name']}{pax_tag}: {info['status']} ({info['x']:.2f}, {info['y']:.2f})",
                            info["trail_color"],
                        )
                    )

                if legend_lines:
                    banner_h = 12 + 24 * len(legend_lines)
                    cv2.rectangle(frame, (8, 8), (min(w - 8, 430), 8 + banner_h), (25, 25, 25), -1)
                    for idx, (text, color) in enumerate(legend_lines):
                        cv2.putText(
                            frame,
                            text,
                            (16, 30 + idx * 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            1,
                            cv2.LINE_AA,
                        )

                if not map_window_ready:
                    cv2.namedWindow(MAP_WINDOW_NAME, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(MAP_WINDOW_NAME, max(1, w // 2), max(1, h // 2))
                    map_window_ready = True

                cv2.imshow(MAP_WINDOW_NAME, frame)
                did_show = True

        if SHOW_YOLO_WINDOWS or SHOW_LANE_WINDOWS:
            with DISPLAY_LOCK:
                cam_snapshot = {
                    aid: dict(DISPLAY_CAMERA_FRAMES[aid])
                    for aid in actor_ids
                    if aid in DISPLAY_CAMERA_FRAMES
                }

            if cam_snapshot:
                if SHOW_YOLO_WINDOWS:
                    yolo_tiles = []
                    for aid in actor_ids:
                        entry = cam_snapshot.get(aid)
                        if entry is not None and entry.get("annotated") is not None:
                            tile = cv2.resize(
                                entry["annotated"],
                                (CAMERA_TILE_WIDTH, CAMERA_TILE_HEIGHT),
                                interpolation=cv2.INTER_AREA,
                            )
                        else:
                            tile = _make_placeholder_tile(
                                f"Car {aid}", CAMERA_TILE_WIDTH, CAMERA_TILE_HEIGHT, 3
                            )
                        cv2.putText(
                            tile,
                            f"Car {aid}",
                            (12, 26),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            (0, 255, 255),
                            2,
                        )
                        yolo_tiles.append(tile)
                    combined_yolo = np.hstack(yolo_tiles)
                    if not yolo_window_ready:
                        cv2.namedWindow(YOLO_WINDOW_NAME, cv2.WINDOW_NORMAL)
                        yolo_window_ready = True
                    cv2.imshow(YOLO_WINDOW_NAME, combined_yolo)
                    did_show = True

                if SHOW_LANE_WINDOWS:
                    lane_h = int(round(CAMERA_TILE_HEIGHT * (470.0 / 820.0)))
                    lane_tiles = []
                    for aid in actor_ids:
                        entry = cam_snapshot.get(aid)
                        if entry is not None and entry.get("raw") is not None:
                            mask = _compute_lane_mask(entry["raw"])
                            tile = cv2.resize(
                                mask,
                                (CAMERA_TILE_WIDTH, lane_h),
                                interpolation=cv2.INTER_AREA,
                            )
                        else:
                            tile = _make_placeholder_tile(
                                f"Car {aid}", CAMERA_TILE_WIDTH, lane_h, 1
                            )
                        cv2.putText(
                            tile,
                            f"Car {aid}",
                            (12, 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            255,
                            2,
                        )
                        lane_tiles.append(tile)
                    combined_lane = np.hstack(lane_tiles)
                    if not lane_window_ready:
                        cv2.namedWindow(LANE_WINDOW_NAME, cv2.WINDOW_NORMAL)
                        lane_window_ready = True
                    cv2.imshow(LANE_WINDOW_NAME, combined_lane)
                    did_show = True

        if did_show:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("l"):
                for evt in DISPLAY_DEBUG_EVENTS.values():
                    evt.set()

        time.sleep(period)

    try:
        cv2.destroyAllWindows()
    except Exception:
        pass


# ==============================================================================
# MOTION EXECUTION & PERCEPTION-DRIVEN CONTROL
# ==============================================================================
def _step_ekf(qcar, gps, ekf, dt, last_delta=0.0):
    """Read vehicle sensors and advance EKF estimate (uses actual steering angle delta)."""
    qcar.read()
    if gps.readGPS():
        y_gps = np.array([gps.position[0], gps.position[1], gps.orientation[2]])
        ekf.update([qcar.motorTach, last_delta], dt, y_gps, qcar.gyroscope[2])
    else:
        ekf.update([qcar.motorTach, last_delta], dt, None, qcar.gyroscope[2])
    return (
        float(ekf.x_hat[0, 0]),
        float(ekf.x_hat[1, 0]),
        float(ekf.x_hat[2, 0]),
        float(qcar.motorTach),
    )


def wait_keep_alive(agent, qcar, gps, ekf, duration, status_label="WAITING"):
    start_time = time.time()
    prev_t = time.perf_counter()
    nominal_dt = 1.0 / CONTROLLER_RATE
    print(f"[{agent.name}] Waiting for {duration:.1f}s ({status_label})...")
    while (time.time() - start_time < duration) and (not STOP_EVENT.is_set()):
        now_t = time.perf_counter()
        dt = float(np.clip(now_t - prev_t, 1e-4, 0.1))
        prev_t = now_t

        x, y, th, v = _step_ekf(qcar, gps, ekf, dt, last_delta=0.0)
        agent.update_shared_pose(x, y, th, speed=v, status=status_label, yielding_to=None)
        qcar.write(0.0, 0.0)
        elapsed = time.perf_counter() - now_t
        if elapsed < nominal_dt * 0.5:
            time.sleep(nominal_dt - elapsed)


def drive_to_start_pose(
    agent,
    qcar,
    gps,
    ekf,
    speed_ctrl,
    start_position,
    start_yaw_deg,
    target_speed=0.45,
    position_tolerance=0.10,
    yaw_tolerance_deg=10.0,
    max_seconds=15.0,
):
    """Smoothly pull into the vehicle's initial position and make ONE final stop."""
    nominal_dt = 1.0 / CONTROLLER_RATE
    align_speed = min(float(target_speed), 0.45)
    target_xy = np.array(start_position[:2], dtype=float)
    target_yaw = wrap_to_pi(np.deg2rad(start_yaw_deg))
    max_steer = np.pi / 6

    prev_t = time.perf_counter()
    last_delta = 0.0

    def step_state():
        nonlocal prev_t
        now_t = time.perf_counter()
        dt_val = float(np.clip(now_t - prev_t, 1e-4, 0.1))
        prev_t = now_t
        x_, y_, th_, v_ = _step_ekf(qcar, gps, ekf, dt_val, last_delta=last_delta)
        agent.update_shared_pose(
            x_, y_, th_, speed=v_, status="ALIGNING_HUB", yielding_to=None
        )
        return x_, y_, th_, v_, dt_val, now_t

    x, y, th, _, _, _ = step_state()
    current_xy = np.array([x, y], dtype=float)
    if float(np.linalg.norm(target_xy - current_xy)) > position_tolerance:
        t_vals = np.linspace(0.0, 1.0, 20)
        path = (current_xy[None, :] * (1.0 - t_vals[:, None])) + (
            target_xy[None, :] * t_vals[:, None]
        )
        waypoints = path.T
        steer_ctrl = SteeringController(waypoints=waypoints, k=0.4, cyclic=False)
        steer_ctrl.wpi = int(
            np.argmin(np.linalg.norm(waypoints.T - current_xy, axis=1))
        )

        start_time = time.time()
        while (time.time() - start_time < max_seconds) and (not STOP_EVENT.is_set()):
            x, y, th, v, dt_val, loop_start = step_state()
            dist_to_target = float(np.linalg.norm(np.array([x, y]) - target_xy))
            if dist_to_target <= position_tolerance or steer_ctrl.wpi >= steer_ctrl.N - 2:
                break

            p_front = np.array([x, y]) + np.array([np.cos(th), np.sin(th)]) * 0.2
            thr = speed_ctrl.update(v, align_speed, dt_val)
            str_ang = steer_ctrl.update(p_front, th, v)
            last_delta = str_ang
            qcar.write(thr, str_ang)

            elapsed = time.perf_counter() - loop_start
            if elapsed < nominal_dt * 0.5:
                time.sleep(nominal_dt - elapsed)

    # Continue seamlessly into yaw alignment (without stopping first) only if needed
    yaw_tolerance = np.deg2rad(yaw_tolerance_deg)
    align_start = time.time()
    while (time.time() - align_start < min(max_seconds, 4.0)) and (
        not STOP_EVENT.is_set()
    ):
        x, y, th, v, dt_val, loop_start = step_state()
        yaw_error = wrap_to_pi(target_yaw - th)
        dist_from_target = float(np.linalg.norm(np.array([x, y]) - target_xy))
        if abs(yaw_error) <= yaw_tolerance or dist_from_target > 0.35:
            break

        steering = float(np.clip(1.5 * yaw_error, -max_steer, max_steer))
        thr = speed_ctrl.update(v, align_speed, dt_val)
        last_delta = steering
        qcar.write(thr, steering)

        elapsed = time.perf_counter() - loop_start
        if elapsed < nominal_dt * 0.5:
            time.sleep(nominal_dt - elapsed)

    # Single final stop at the initial position
    qcar.write(0.0, 0.0)
    speed_ctrl.reset()


def drive_to_target_hybrid(
    agent,
    qcar,
    gps,
    ekf,
    node_sequence,
    final_coord,
    speed_ctrl,
    target_speed,
    steering_k,
    status_label="DRIVING",
    stop_on_arrival=True,
):
    """Track truncated CustomRoadMap waypoints with full perception + V2V safety logic."""
    nominal_dt = 1.0 / CONTROLLER_RATE
    roadmap = agent.roadmap
    perception_queue = agent.perception_queue
    speed_ctrl.reset()

    # Independent per-leg perception state machines
    stop_sign_start_time = 0.0
    yield_sign_start_time = 0.0
    stop_sign_last_seen_time = 0.0
    yield_sign_last_seen_time = 0.0
    is_stopped_for_sign = False
    is_stopped_for_yield = False
    last_perception_update = time.time()
    current_detections = []

    cone_avoid_active = False
    cone_avoid_elapsed = 0.0
    cone_avoid_cooldown_until = 0.0

    ped_stop_latched = False
    ped_stop_start_time = 0.0
    ped_clear_start_time = 0.0

    v2v_yield_start_time = 0.0
    v2v_priority_until = 0.0
    was_stopped = False
    last_stop_reasons_key = ()

    # Refresh current pose before anchoring on path
    x0, y0, th0, v0 = _step_ekf(qcar, gps, ekf, nominal_dt, last_delta=0.0)
    current_pos = np.array([x0, y0], dtype=float)

    truncated_waypoints, start_idx, closest_idx, snap_dist, total_wps = (
        build_truncated_waypoints(
            roadmap, node_sequence, final_coord, current_pos=current_pos
        )
    )
    if truncated_waypoints is None:
        print(
            f"[{agent.name}] Error: Failed to generate waypoints for {node_sequence}."
        )
        qcar.write(0.0, 0.0)
        return False

    print(
        f"[{agent.name}] Path {node_sequence} has {total_wps} waypoints. "
        f"Closest to {final_coord} is wp {closest_idx} (dist={snap_dist:.3f}m), "
        f"starting at wp {start_idx}."
    )

    if truncated_waypoints.shape[1] < 2 or start_idx >= truncated_waypoints.shape[1] - 2:
        print(f"[{agent.name}] Already at target waypoint on path.")
        if stop_on_arrival:
            qcar.write(0.0, 0.0)
        return True

    steer_ctrl = SteeringController(
        waypoints=truncated_waypoints, k=steering_k, cyclic=False
    )
    steer_ctrl.wpi = start_idx

    last_nav_debug_print_time = 0.0
    last_debug_wpi = int(steer_ctrl.wpi)
    last_delta = 0.0
    prev_t = time.perf_counter()

    if NAV_DEBUG:
        print(
            f"[{agent.name}][NavDebug] start | nodes={node_sequence} final={final_coord} "
            f"wps={truncated_waypoints.shape[1]} start_wpi={steer_ctrl.wpi}"
        )

    while not STOP_EVENT.is_set():
        loop_start = time.perf_counter()
        dt = float(np.clip(loop_start - prev_t, 1e-4, 0.1))
        prev_t = loop_start
        current_time = time.time()

        # Drain queue to retain the freshest YOLO detections
        try:
            while not perception_queue.empty():
                data = perception_queue.get_nowait()
                current_detections = data.get("detections", [])
                last_perception_update = current_time
        except queue.Empty:
            pass

        if current_time - last_perception_update > STALE_OBJECT_TIMEOUT:
            current_detections = []

        x, y, th, v = _step_ekf(qcar, gps, ekf, dt, last_delta=last_delta)

        should_stop = False
        stop_reasons = []
        stop_sign_visible = False
        yield_sign_visible = False
        pedestrian_visible = False
        cone_detected_center = False

        for obj in current_detections:
            cls_name = obj["class"]
            obj_w = obj["width"]
            obj_h = obj["height"]
            obj_x = obj["x"]

            if cls_name == "pedestrian":
                if (
                    obj_w > PEDESTRIAN_MIN_WIDTH_FOR_STOP
                    and PEDESTRIAN_X_MIN < obj_x < PEDESTRIAN_X_MAX
                ):
                    pedestrian_visible = True
            elif cls_name == "stop_sign":
                if obj_w > STOP_SIGN_MIN_WIDTH:
                    stop_sign_visible = True
                    stop_sign_last_seen_time = current_time
            elif cls_name == "yield_sign":
                if obj_w > YIELD_SIGN_MIN_WIDTH:
                    yield_sign_visible = True
                    yield_sign_last_seen_time = current_time
            elif (
                cls_name == "green_light"
                and 480 > obj_x > 335
                and 32 > obj_h > 26
                and 18 > obj_w > 10
            ):
                should_stop = False
                stop_reasons = []
            elif (
                cls_name in ("red_light", "yellow_light")
                and 480 > obj_x > 335
                and 32 > obj_h > 26
                and 18 > obj_w > 10
            ):
                should_stop = True
                stop_reasons.append(cls_name)
            elif (
                cls_name == "cone"
                and CONE_CENTER_THIRD_MIN_X < obj_x < CONE_CENTER_THIRD_MAX_X
                and obj_h > 75
                and obj_w > 75
            ):
                cone_detected_center = True

        if agent.debug_snapshot_event.is_set():
            agent.debug_snapshot_event.clear()
            cone_detections = [o for o in current_detections if o["class"] == "cone"]
            if cone_detections:
                print(f"[{agent.name}] Cone snapshot:")
                for obj in cone_detections:
                    print(
                        f"  cone: width={obj['width']:.1f}, height={obj['height']:.1f}, x={obj['x']:.1f}"
                    )
            else:
                print(f"[{agent.name}] Cone snapshot: no cones detected")

        if not ENABLE_PERCEPTION_STOPS:
            should_stop = False
            stop_reasons = []
        else:
            # Yield sign state machine (0.5s pause)
            if yield_sign_visible and not is_stopped_for_yield:
                should_stop = True
                stop_reasons.append("yield_sign")
                if yield_sign_start_time == 0.0:
                    yield_sign_start_time = current_time
                elif current_time - yield_sign_start_time > YIELD_SIGN_WAIT_TIME_S:
                    is_stopped_for_yield = True
                    yield_sign_start_time = 0.0
            elif (
                not yield_sign_visible
                and current_time - yield_sign_last_seen_time > SIGN_REARM_TIME_S
            ):
                yield_sign_start_time = 0.0
                is_stopped_for_yield = False

            # Stop sign state machine (3.0s full stop)
            if stop_sign_visible and not is_stopped_for_sign:
                should_stop = True
                stop_reasons.append("stop_sign")
                if stop_sign_start_time == 0.0:
                    stop_sign_start_time = current_time
                elif current_time - stop_sign_start_time > STOP_SIGN_WAIT_TIME_S:
                    is_stopped_for_sign = True
                    stop_sign_start_time = 0.0
            elif (
                not stop_sign_visible
                and current_time - stop_sign_last_seen_time > SIGN_REARM_TIME_S
            ):
                stop_sign_start_time = 0.0
                is_stopped_for_sign = False

            # Pedestrian crossing latch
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
                if stopped_long_enough and (not pedestrian_visible):
                    if ped_clear_start_time == 0.0:
                        ped_clear_start_time = current_time
                    elif (current_time - ped_clear_start_time) >= PED_CLEAR_TIME_S:
                        ped_stop_latched = False
                        ped_stop_start_time = 0.0
                        ped_clear_start_time = 0.0

        # Traffic cone obstacle avoidance maneuver
        if (
            cone_detected_center
            and not cone_avoid_active
            and current_time >= cone_avoid_cooldown_until
        ):
            cone_avoid_active = True
            cone_avoid_elapsed = 0.0

        cone_avoid_steer = 0.0
        if cone_avoid_active:
            if cone_avoid_elapsed < CONE_AVOID_PHASE_DURATION_S:
                cone_avoid_steer = CONE_AVOID_LEFT_STEER
            elif cone_avoid_elapsed < (2.0 * CONE_AVOID_PHASE_DURATION_S):
                cone_avoid_steer = CONE_AVOID_RIGHT_STEER
            else:
                cone_avoid_active = False
                cone_avoid_elapsed = 0.0
                cone_avoid_cooldown_until = current_time + CONE_AVOID_COOLDOWN_S

        if cone_avoid_active:
            should_stop = False
            stop_reasons = []

        # V2V forward collision yielding (evaluated last so safety overrides cone swerve)
        v2v_blocking_id = None
        if ENABLE_V2V_COLLISION_AVOIDANCE:
            with VEHICLE_POSES_LOCK:
                other_poses = {
                    aid: dict(info)
                    for aid, info in VEHICLE_POSES.items()
                    if aid != agent.actor_id
                }
            v2v_stop, v2v_blocking_id, v2v_yield_start_time, v2v_priority_until = (
                evaluate_v2v_yield(
                    self_id=agent.actor_id,
                    self_pose=(x, y, th),
                    other_poses=other_poses,
                    now=current_time,
                    yield_start_time=v2v_yield_start_time,
                    priority_until=v2v_priority_until,
                )
            )
            if v2v_stop:
                should_stop = True
                stop_reasons.append(f"v2v_car_{v2v_blocking_id}")

        # Advance cone avoidance timer only while actually moving (not paused for V2V)
        if cone_avoid_active and not should_stop:
            cone_avoid_elapsed += dt

        # Non-spammy transition log so traffic/V2V pauses are clearly distinct from pickup/dropoff stops
        reasons_key = tuple(sorted(set(stop_reasons)))
        if should_stop and ((not was_stopped) or (reasons_key != last_stop_reasons_key)):
            reason_text = ", ".join(reasons_key) if reasons_key else "unspecified"
            print(f"[{agent.name}] Temporary pause during {status_label}: {reason_text}")
            was_stopped = True
            last_stop_reasons_key = reasons_key
        elif (not should_stop) and was_stopped:
            print(f"[{agent.name}] Resuming {status_label}")
            was_stopped = False
            last_stop_reasons_key = ()

        display_status = (
            f"{status_label}[STOP:{stop_reasons[0]}]" if should_stop and stop_reasons else status_label
        )
        agent.update_shared_pose(
            x,
            y,
            th,
            speed=v,
            status=display_status,
            yielding_to=v2v_blocking_id,
        )

        segment_heading_error_deg = 0.0
        heading_alignment = 0.0
        if NAV_DEBUG and steer_ctrl.N > 1:
            seg_idx = min(max(steer_ctrl.wpi, 0), steer_ctrl.N - 2)
            seg_vec = steer_ctrl.wp[:2, seg_idx + 1] - steer_ctrl.wp[:2, seg_idx]
            seg_norm = float(np.linalg.norm(seg_vec))
            if seg_norm > 1e-6:
                seg_uv = seg_vec / seg_norm
                heading_vec = np.array([np.cos(th), np.sin(th)])
                heading_alignment = float(np.dot(heading_vec, seg_uv))
                seg_yaw = float(np.arctan2(seg_uv[1], seg_uv[0]))
                segment_heading_error_deg = float(np.degrees(wrap_to_pi(seg_yaw - th)))

        if should_stop:
            speed_ctrl.reset()
            last_delta = 0.0
            qcar.write(0.0, 0.0)
            if NAV_DEBUG and (
                current_time - last_nav_debug_print_time >= NAV_DEBUG_INTERVAL_S
            ):
                print(
                    f"[{agent.name}][NavDebug] STOP | pos=({x:.3f},{y:.3f}) "
                    f"th={np.degrees(th):.1f}deg v={v:.3f} "
                    f"wpi={steer_ctrl.wpi}/{steer_ctrl.N - 1} "
                    f"herr={segment_heading_error_deg:.1f}deg align={heading_alignment:.2f} "
                    f"reasons={sorted(set(stop_reasons)) if stop_reasons else ['unspecified']}"
                )
                last_nav_debug_print_time = current_time
        else:
            p_front = np.array([x, y]) + np.array([np.cos(th), np.sin(th)]) * 0.2
            leg_speed = float(target_speed)
            if cone_avoid_active:
                leg_speed = min(leg_speed, CONE_AVOID_TARGET_SPEED)
            thr = speed_ctrl.update(v, leg_speed, dt)
            if cone_avoid_active:
                str_ang = cone_avoid_steer
            else:
                str_ang = steer_ctrl.update(p_front, th, v)
            last_delta = str_ang
            qcar.write(thr, str_ang)

            if NAV_DEBUG:
                if steer_ctrl.wpi != last_debug_wpi:
                    print(
                        f"[{agent.name}][NavDebug] SEGMENT ADVANCE | "
                        f"{last_debug_wpi} -> {steer_ctrl.wpi} at pos=({x:.3f},{y:.3f})"
                    )
                    last_debug_wpi = int(steer_ctrl.wpi)
                if current_time - last_nav_debug_print_time >= NAV_DEBUG_INTERVAL_S:
                    print(
                        f"[{agent.name}][NavDebug] GO | pos=({x:.3f},{y:.3f}) "
                        f"th={np.degrees(th):.1f}deg v={v:.3f}->{leg_speed:.3f} "
                        f"thr={thr:.3f} steer={np.degrees(str_ang):.1f}deg "
                        f"wpi={steer_ctrl.wpi}/{steer_ctrl.N - 1} "
                        f"herr={segment_heading_error_deg:.1f}deg align={heading_alignment:.2f}"
                    )
                    last_nav_debug_print_time = current_time

            if steer_ctrl.wpi >= steer_ctrl.N - 2:
                print(f"[{agent.name}] Reached target waypoint on path.")
                if stop_on_arrival:
                    qcar.write(0.0, 0.0)
                return True

        elapsed = time.perf_counter() - loop_start
        if elapsed < nominal_dt * 0.5:
            time.sleep(nominal_dt - elapsed)

    qcar.write(0.0, 0.0)
    return False


def vehicle_control_worker(agent):
    """Persistent thread owning one QCar's HIL, GPS, and EKF interfaces at 100 Hz."""
    nominal_dt = 1.0 / CONTROLLER_RATE
    speed_ctrl = SpeedController()
    qcar = None
    gps = None

    try:
        print(
            f"[{agent.name}] Connecting QCar (hilPort={agent.hil_port}, "
            f"gpsPort={agent.gps_port}, lidarIdealPort={agent.lidar_ideal_port})..."
        )
        qcar = QCar(
            readMode=1,
            frequency=CONTROLLER_RATE,
            hilPort=agent.hil_port,
        )
        ekf = QCarEKF(x_0=agent.initial_pose)
        gps = QCarGPS(
            initialPose=agent.initial_pose,
            calibrate=False,
            gpsPort=agent.gps_port,
            lidarIdealPort=agent.lidar_ideal_port,
        )
        agent.set_led(MAGENTA)
        agent.update_shared_pose(
            agent.initial_pose[0],
            agent.initial_pose[1],
            agent.initial_pose[2],
            speed=0.0,
            status="IDLE",
            yielding_to=None,
            passenger_id=None,
        )
        agent.ready_event.set()

        prev_t = time.perf_counter()
        with qcar, gps:
            while not STOP_EVENT.is_set():
                # Check whether a new mission has been dispatched to this vehicle
                mission = None
                if agent.mission_event.is_set():
                    with agent.mission_lock:
                        mission = agent.pending_mission
                        agent.pending_mission = None
                        agent.mission_event.clear()

                if mission is not None:
                    try:
                        _execute_vehicle_mission(agent, qcar, gps, ekf, speed_ctrl, mission)
                    except Exception as exc:
                        print(
                            f"[{agent.name}] Mission error: {exc}",
                            file=sys.stderr,
                        )
                        qcar.write(0.0, 0.0)
                    finally:
                        agent.set_led(MAGENTA)
                        agent.update_shared_pose(
                            float(ekf.x_hat[0, 0]),
                            float(ekf.x_hat[1, 0]),
                            float(ekf.x_hat[2, 0]),
                            speed=0.0,
                            status="IDLE",
                            yielding_to=None,
                            passenger_id=None,
                        )
                        agent.mission_done_event.set()
                        prev_t = time.perf_counter()
                    continue

                # Idle keep-alive: drain HIL task buffer & update EKF continuously
                now_t = time.perf_counter()
                dt = float(np.clip(now_t - prev_t, 1e-4, 0.1))
                prev_t = now_t

                x, y, th, v = _step_ekf(qcar, gps, ekf, dt, last_delta=0.0)
                agent.update_shared_pose(
                    x, y, th, speed=v, status="IDLE", yielding_to=None
                )
                qcar.write(0.0, 0.0)

                elapsed = time.perf_counter() - now_t
                if elapsed < nominal_dt * 0.5:
                    time.sleep(nominal_dt - elapsed)

            qcar.write(0.0, 0.0)

    except Exception as exc:
        agent.init_error = exc
        print(f"[{agent.name}] Fatal control worker error: {exc}", file=sys.stderr)
        agent.ready_event.set()
        agent.mission_done_event.set()
    finally:
        print(f"[{agent.name}] Control thread stopped.")


def _execute_vehicle_mission(agent, qcar, gps, ekf, speed_ctrl, mission):
    pax_id = mission["passenger_id"]
    pickup_coords = mission["pickup_coords"]
    dropoff_coords = mission["dropoff_coords"]
    path_to_pickup = mission["path_to_pickup"]
    path_to_dropoff = mission["path_to_dropoff"]
    path_to_hub = mission["path_to_hub"]
    target_speed = mission["speed"]
    steering_k = mission["steering_k"]

    with agent.state_lock:
        agent.assigned_passenger_id = pax_id
        agent.at_home = False

    print(
        f"[{agent.name}] Status: Awaiting start for Passenger {pax_id} (Magenta)"
    )
    agent.set_led(MAGENTA)
    wait_keep_alive(agent, qcar, gps, ekf, 2.0, status_label=f"START_P{pax_id}")
    if STOP_EVENT.is_set():
        return

    print(
        f"[{agent.name}] Status: Moving to Passenger {pax_id} Pickup {pickup_coords} "
        f"(Green) via {path_to_pickup}"
    )
    agent.set_led(GREEN)
    reached_pickup = drive_to_target_hybrid(
        agent,
        qcar,
        gps,
        ekf,
        path_to_pickup,
        pickup_coords,
        speed_ctrl,
        target_speed=target_speed,
        steering_k=steering_k,
        status_label=f"TO_PICKUP_P{pax_id}",
    )
    if (not reached_pickup) or STOP_EVENT.is_set():
        return

    print(f"[{agent.name}] STOP 1/2: Picking up Passenger {pax_id} (5.0s, Blue)")
    agent.set_led(BLUE)
    wait_keep_alive(agent, qcar, gps, ekf, 5.0, status_label=f"PICKUP_P{pax_id}")
    mark_display_stage_complete(agent.actor_id, "pickup")
    if STOP_EVENT.is_set():
        return

    print(
        f"[{agent.name}] Status: Moving to Passenger {pax_id} Drop-off {dropoff_coords} "
        f"(Blue) via {path_to_dropoff}"
    )
    reached_dropoff = drive_to_target_hybrid(
        agent,
        qcar,
        gps,
        ekf,
        path_to_dropoff,
        dropoff_coords,
        speed_ctrl,
        target_speed=target_speed,
        steering_k=steering_k,
        status_label=f"TO_DROPOFF_P{pax_id}",
    )
    if (not reached_dropoff) or STOP_EVENT.is_set():
        return

    print(f"[{agent.name}] STOP 2/2: Dropping off Passenger {pax_id} (5.0s, Orange)")
    agent.set_led(ORANGE)
    wait_keep_alive(agent, qcar, gps, ekf, 5.0, status_label=f"DROPOFF_P{pax_id}")
    mark_display_stage_complete(agent.actor_id, "dropoff")
    if STOP_EVENT.is_set():
        return

    if RETURN_TO_HUB and path_to_hub:
        print(
            f"[{agent.name}] Status: Returning to initial position (Node {agent.home_node}) "
            f"via {path_to_hub}"
        )
        agent.set_led(GREEN)
        # Keep rolling seamlessly into drive_to_start_pose so there is only ONE final stop
        reached_hub = drive_to_target_hybrid(
            agent,
            qcar,
            gps,
            ekf,
            path_to_hub,
            agent.home_hub_target,
            speed_ctrl,
            target_speed=target_speed,
            steering_k=steering_k,
            status_label="TO_HUB",
            stop_on_arrival=False,
        )
        if reached_hub and not STOP_EVENT.is_set():
            drive_to_start_pose(
                agent,
                qcar,
                gps,
                ekf,
                speed_ctrl,
                agent.home_pos,
                agent.home_orientation_deg[2],
                target_speed=target_speed,
            )
            agent.set_led(MAGENTA)
            with agent.state_lock:
                agent.at_home = True
                agent.last_edge = None
                agent.last_edge_idx = None
                agent.last_next_node = agent.home_node
            print(
                f"[{agent.name}] FINAL STOP: Returned to initial position "
                f"(Node {agent.home_node}). Waiting for next mission."
            )
        else:
            qcar.write(0.0, 0.0)
    else:
        with agent.state_lock:
            agent.at_home = False
            agent.last_edge = (
                tuple(mission["dropoff_prefix"])
                if mission.get("dropoff_prefix")
                else None
            )
            agent.last_edge_idx = mission.get("dropoff_edge_idx")
            agent.last_next_node = mission.get("dropoff_next_node", agent.home_node)
        print(
            f"[{agent.name}] Mission complete. Standing by at drop-off {dropoff_coords}."
        )


# ==============================================================================
# ROADMAP HELPERS & USER INPUT
# ==============================================================================
def draw_all_roads(qlabs, roadmap, sample_step=10, z=0.02):
    """Draw all edges in the roadmap as green path overlays."""
    overlay_shape = QLabsBasicShape(qlabs)
    actor_id = 1000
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
                configuration=1,
                waitForConfirmation=False,
            )
            actor_id += 1
            if actor_id > 9000:
                return


def collect_roadmap_waypoints(roadmap, fallback_step=0.05):
    points = []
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
            continue
        points.append(edge.waypoints[:2, :].T)

    if not points:
        return np.empty((0, 2))
    return np.vstack(points)


def get_roadmap_waypoints(roadmap=None):
    global ROADMAP_WAYPOINTS
    if ROADMAP_WAYPOINTS is None:
        rm = roadmap if roadmap is not None else CustomRoadMap()
        ROADMAP_WAYPOINTS = collect_roadmap_waypoints(rm)
    return ROADMAP_WAYPOINTS


def get_valid_coordinate(prompt, default_coords, roadmap=None):
    """Prompt until a valid road coordinate (or 'q' to quit) is entered."""
    while not STOP_EVENT.is_set():
        try:
            user_in = input(prompt).strip()
            if user_in.lower() in ("q", "quit", "exit"):
                return None

            if user_in == "":
                coords = list(default_coords)
            else:
                coords = list(map(float, user_in.split(",")[:2]))
                if len(coords) < 2:
                    print("Error: Provide two numbers separated by a comma (x,y).")
                    continue

            waypoints = get_roadmap_waypoints(roadmap)
            is_valid, min_linf = is_point_in_waypoint_box(coords, waypoints)
            if not is_valid:
                print(
                    f"Invalid: point must be within a +/-{VALID_WAYPOINT_BOX_HALF_SIZE}m "
                    f"square of a waypoint (closest square distance is {min_linf:.3f}m)."
                )
                continue

            if is_point_in_crosswalk(coords):
                print("Invalid: pickup/dropoff cannot be placed on a crosswalk.")
                continue

            return [float(coords[0]), float(coords[1])]
        except ValueError:
            print("Invalid format. Use x,y with numbers (e.g., 0.125, 4.395) or 'q' to quit.")
        except EOFError:
            return None
    return None


def get_two_passengers_input(roadmap=None):
    """Collect validated (pickup, dropoff) pairs for Passenger 1 and Passenger 2."""
    passengers = []
    for default_pax in DEFAULT_PASSENGERS:
        pax_id = default_pax["id"]
        def_p = default_pax["pickup"]
        def_d = default_pax["dropoff"]
        print(f"\n[Passenger {pax_id}] (type 'q' to exit)")
        pickup = get_valid_coordinate(
            f"  Enter Passenger {pax_id} Pickup x,y "
            f"[Enter for default {def_p[0]:.3f}, {def_p[1]:.3f}]: ",
            def_p,
            roadmap=roadmap,
        )
        if pickup is None:
            return None

        dropoff = get_valid_coordinate(
            f"  Enter Passenger {pax_id} Dropoff x,y "
            f"[Enter for default {def_d[0]:.3f}, {def_d[1]:.3f}]: ",
            def_d,
            roadmap=roadmap,
        )
        if dropoff is None:
            return None

        passengers.append({"id": pax_id, "pickup": pickup, "dropoff": dropoff})

    pickup_sep = math.hypot(
        passengers[0]["pickup"][0] - passengers[1]["pickup"][0],
        passengers[0]["pickup"][1] - passengers[1]["pickup"][1],
    )
    if pickup_sep < 0.5:
        print(
            f"Note: Passenger 1 and 2 pickups are only {pickup_sep:.2f}m apart; "
            "V2V yielding will queue the arriving vehicle safely."
        )

    return passengers


def get_yes_no_input(prompt, default=False):
    while not STOP_EVENT.is_set():
        try:
            user_in = input(prompt).strip().lower()
        except EOFError:
            return default
        if user_in == "":
            return default
        if user_in in ("y", "yes"):
            return True
        if user_in in ("n", "no"):
            return False
        print("Invalid input. Enter y or n.")
    return default


def resolve_steering_k_for_speed(speed):
    if speed == 1.0:
        return 0.4
    elif speed == 1.25:
        return 0.3
    return 0.2


def get_speed_selection():
    while not STOP_EVENT.is_set():
        try:
            user_in = input(
                "\nSelect mission speed 1, 1.25, or 1.5 m/s [Enter for default 1]: "
            ).strip()
        except EOFError:
            return None, None
        if user_in.lower() in ("q", "quit", "exit"):
            return None, None
        if user_in == "":
            speed = BASE_SPEED
        else:
            try:
                speed = float(user_in)
            except ValueError:
                print("Invalid speed. Enter 1, 1.25, or 1.5.")
                continue

        matched = next(
            (opt for opt in SPEED_OPTIONS if abs(speed - opt) < 1e-6),
            None,
        )
        if matched is None:
            print("Invalid speed. Enter 1, 1.25, or 1.5.")
            continue

        return matched, resolve_steering_k_for_speed(matched)
    return None, None


def print_assignment_summary(vehicle_states, passengers, result):
    cost_matrix = result["cost_matrix"]
    metric = result["metric"]
    print("\n================ CLOSEST-CAR ASSIGNMENT ================")
    for vs in vehicle_states:
        print(
            f"  {vs['name']} current pose: ({vs['pos'][0]:.3f}, {vs['pos'][1]:.3f}) "
            f"[anchor node {vs['start_node']}]"
        )
    print(f"  Distance metric: {metric.upper()}")
    for v_idx, vs in enumerate(vehicle_states):
        for p_idx, pax in enumerate(passengers):
            ev = cost_matrix[(v_idx, p_idx)]
            r_str = (
                f"{ev['route_dist']:.2f}m"
                if math.isfinite(ev["route_dist"])
                else "UNREACHABLE"
            )
            print(
                f"    {vs['name']} -> Passenger {pax['id']} pickup {pax['pickup']}: "
                f"route={r_str}, euclidean={ev['euclidean_dist']:.2f}m"
            )
    print(
        f"  Option A (Car 0->P1, Car 1->P2) total: {result['option_a_cost']:.2f}m\n"
        f"  Option B (Car 0->P2, Car 1->P1) total: {result['option_b_cost']:.2f}m\n"
        f"  Selected: Option {result['selected_option']}"
    )
    for v_idx, p_idx, ev in result["assignments"]:
        vs = vehicle_states[v_idx]
        pax = passengers[p_idx]
        print(
            f"  ==> {vs['name']} ASSIGNED to Passenger {pax['id']} "
            f"(pickup={pax['pickup']}, dropoff={pax['dropoff']}, "
            f"route={ev['route_dist']:.2f}m, euclidean={ev['euclidean_dist']:.2f}m)"
        )
    print("========================================================\n")


# ==============================================================================
# WORLD & MULTI-AGENT SETUP
# ==============================================================================
def setup(qlabs, enable_cone=False):
    """Build the 1:10 ACC Studio environment and spawn two QCar 2s via MultiAgent."""
    hSystem = QLabsSystem(qlabs)
    hSystem.set_title_string(
        "ACC Multi-Vehicle Autonomous Driving", waitForConfirmation=True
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

    # Free cameras (overhead + angled overview)
    camera1 = QLabsFreeCamera(qlabs)
    camera1.spawn_degrees(location=[0.15, 1.7, 5], rotation=[0, 90, 0])

    camera2 = QLabsFreeCamera(qlabs)
    camera2.spawn_degrees(
        location=[-0.36 + x_offset, -3.691 + y_offset, 2.652],
        rotation=[0, 47, 90],
    )
    camera2.possess()

    myStopSign = QLabsStopSign(qlabs)
    for loc, rot in [
        ([-1.5, 3.6, 0.006], [0, 0, -35]),
        ([-1.5, 2.2, 0.006], [0, 0, 35]),
        ([2.410, 0.206, 0.006], [0, 0, -90]),
        ([1.766, 1.697, 0.006], [0, 0, 90]),
    ]:
        myStopSign.spawn_degrees(
            location=loc,
            rotation=rot,
            scale=[0.1, 0.1, 0.1],
            waitForConfirmation=False,
        )

    myRoundaboutSign = QLabsRoundaboutSign(qlabs)
    for loc, rot in [
        ([2.392, 2.522, 0.006], [0, 0, -90]),
        ([0.698, 2.483, 0.006], [0, 0, -145]),
        ([0.007, 3.973, 0.006], [0, 0, 135]),
    ]:
        myRoundaboutSign.spawn_degrees(
            location=loc,
            rotation=rot,
            scale=[0.1, 0.1, 0.1],
            waitForConfirmation=False,
        )

    myYieldSign = QLabsYieldSign(qlabs)
    for loc, rot in [
        ([0.0, -1.3, 0.006], [0, 0, -180]),
        ([2.4, 3.2, 0.006], [0, 0, -90]),
        ([1.1, 2.8, 0.006], [0, 0, -145]),
        ([0.49, 3.8, 0.006], [0, 0, 135]),
    ]:
        myYieldSign.spawn_degrees(
            location=loc,
            rotation=rot,
            scale=[0.1, 0.1, 0.1],
            waitForConfirmation=False,
        )

    myCrossWalk = QLabsCrosswalk(qlabs)
    for loc, rot in [
        ([-2 + x_offset, -1.475 + y_offset, 0.01], [0, 0, 0]),
        ([-0.5, 0.95, 0.006], [0, 0, 90]),
        ([0.15, 0.32, 0.006], [0, 0, 0]),
        ([0.75, 0.95, 0.006], [0, 0, 90]),
        ([0.13, 1.57, 0.006], [0, 0, 0]),
        ([1.45, 0.95, 0.006], [0, 0, 90]),
    ]:
        myCrossWalk.spawn_degrees(
            location=loc,
            rotation=rot,
            scale=[0.1, 0.1, 0.075],
            configuration=0,
        )

    mySpline = QLabsBasicShape(qlabs)
    for loc, rot, scale in [
        ([2.21, 0.2, 0.006], [0, 0, 0], [0.27, 0.02, 0.001]),
        ([1.951, 1.68, 0.006], [0, 0, 0], [0.27, 0.02, 0.001]),
        ([-0.05, -1.02, 0.006], [0, 0, 90], [0.38, 0.02, 0.001]),
    ]:
        mySpline.spawn_degrees(
            location=loc,
            rotation=rot,
            scale=scale,
            waitForConfirmation=False,
        )

    if enable_cone:
        trafficCone = QLabsTrafficCone(qlabs)
        trafficCone.spawn_id_degrees(
            actorNumber=200,
            location=[-1.962, 2.602, 0.006],
            rotation=[0, 0, 0],
            scale=[0.3, 0.3, 0.3],
            configuration=0,
            waitForConfirmation=False,
        )

    # Spawn BOTH QCar 2s using MultiAgent (following Multi Vehicle Control/initCars.py).
    # Scale=0.1 selects QCar2_Workspace_studio.rt-win64 automatically per car and writes
    # isolated TCP ports (hilPort, videoPort, lidarPort, gpsPort, lidarIdealPort) to RobotAgents.json.
    qcars_spec = [
        {
            "RobotType": "QCar2",
            "Location": list(cfg["home_pos"]),
            "Rotation": list(cfg["home_orientation_deg"]),
            "Radians": False,
            "Scale": cfg["scale"],
            "ActorNumber": cfg["actor_number"],
        }
        for cfg in VEHICLE_CONFIGS
    ]
    print("Spawning two QCar 2 agents via MultiAgent...")
    my_spawns = MultiAgent(qcars_spec)

    robots_dir = readRobots()
    actors_by_id = {
        int(actor.actorNumber): actor
        for actor in (my_spawns.robotActors or [])
        if getattr(actor, "actorNumber", None) is not None
    }
    return my_spawns, robots_dir, actors_by_id


def terminate():
    """Stop all running QUARC real-time models (matching Multi Vehicle Control cleanup)."""
    if not IS_PHYSICAL_QCAR:
        QLabsRealTime().terminate_all_real_time_models()
        time.sleep(1.0)
        QLabsRealTime().terminate_all_real_time_models()


# ==============================================================================
# MAIN COORDINATOR
# ==============================================================================
def main():
    global ENABLE_PEDESTRIANS, ENABLE_CONE
    STOP_EVENT.clear()
    perception_mod.KILL_THREAD = False
    os.system("cls")

    qlabs = QuanserInteractiveLabs()
    my_spawns = None
    control_threads = []
    perception_threads = []
    display_thread = None

    try:
        print("Connecting to QLabs...")
        if not qlabs.open("localhost"):
            print("Unable to connect to QLabs")
            return
        print("Connected to QLabs")

        QLabsRealTime().terminate_all_real_time_models()
        time.sleep(1.0)
        qlabs.destroy_all_spawned_actors()

        ENABLE_PEDESTRIANS = get_yes_no_input(
            "Enable pedestrian? (y/n) [Enter for default n]: ", default=False
        )
        ENABLE_CONE = get_yes_no_input(
            "Enable traffic cone? (y/n) [Enter for default n]: ", default=False
        )
        if STOP_EVENT.is_set():
            return

        my_spawns, robots_dir, actors_by_id = setup(qlabs, enable_cone=ENABLE_CONE)
        rt_spawn_time = time.time()

        env_qlabs_lock = threading.Lock()
        led_lock = threading.Lock()

        if ENABLE_PEDESTRIANS:
            ped_6_start = [-2.215, 0.216, 0.006]
            ped_6_end = [-1.387, 0.216, 0.006]
            person6 = QLabsPerson(qlabs)
            with env_qlabs_lock:
                person6.spawn_id(
                    actorNumber=105,
                    location=ped_6_start,
                    rotation=[0, 0, 0],
                    scale=[0.1, 0.1, 0.1],
                    configuration=9,
                    waitForConfirmation=True,
                )
                enable_collision_fn = getattr(
                    person6, "enable_collision", None
                ) or getattr(person6, "enable_collsion", None)
                if enable_collision_fn is not None:
                    enable_collision_fn(enable=True, waitForConfirmation=True)
                person6.add_collision_filter(161, waitForConfirmation=True)
            threading.Thread(
                target=pedestrian_patrol,
                args=(person6, ped_6_start, ped_6_end, 0.1, env_qlabs_lock),
                daemon=True,
            ).start()
            print("Pedestrian thread started.")

        # Spawn traffic lights
        traffic_light_1 = QLabsTrafficLight(qlabs)
        traffic_light_2 = QLabsTrafficLight(qlabs)
        traffic_light_3 = QLabsTrafficLight(qlabs)
        traffic_light_4 = QLabsTrafficLight(qlabs)
        with env_qlabs_lock:
            for tl, num, loc, rot in [
                (traffic_light_1, 1, [0.6, 1.55, 0.006], [0, 0, 0]),
                (traffic_light_2, 2, [-0.6, 1.28, 0.006], [0, 0, 90]),
                (traffic_light_3, 3, [-0.37, 0.3, 0.006], [0, 0, 180]),
                (traffic_light_4, 4, [0.75, 0.48, 0.006], [0, 0, -90]),
            ]:
                tl.spawn_id_degrees(
                    actorNumber=num,
                    location=loc,
                    rotation=rot,
                    scale=[0.1, 0.1, 0.1],
                    configuration=0,
                    waitForConfirmation=False,
                )

        print("Starting Traffic Light Sequence...")
        threading.Thread(
            target=traffic_light_logic,
            args=(
                traffic_light_1,
                traffic_light_2,
                traffic_light_3,
                traffic_light_4,
                env_qlabs_lock,
            ),
            daemon=True,
        ).start()

        # Pre-load roadmap & optional shared YOLO model while RT models finish booting
        city_graph = CityGraph()
        roadmap_ref = CustomRoadMap()
        get_roadmap_waypoints(roadmap_ref)

        if DRAW_ALL_ROADS:
            print("Drawing road network overlay...")
            with env_qlabs_lock:
                draw_all_roads(qlabs, roadmap_ref, PATH_SAMPLE_STEP, PATH_Z)

        shared_model = None
        shared_device = None
        model_lock = None
        if SHARE_YOLO_MODEL:
            shared_model, shared_device = load_yolo_model()
            model_lock = threading.Lock()

        remaining_boot = RT_MODEL_BOOT_DELAY_S - (time.time() - rt_spawn_time)
        if remaining_boot > 0:
            print(
                f"Waiting {remaining_boot:.1f}s for both QCar2 real-time models to initialize..."
            )
            if STOP_EVENT.wait(remaining_boot):
                return

        # Build VehicleAgent handles from readRobots() port table (QC2_0 & QC2_1)
        agents = []
        for cfg in VEHICLE_CONFIGS:
            key = cfg["key"]
            if key not in robots_dir:
                raise RuntimeError(
                    f"Expected robot '{key}' in RobotAgents.json, found: {list(robots_dir.keys())}"
                )
            actor = actors_by_id.get(cfg["actor_number"])
            agents.append(VehicleAgent(cfg, robots_dir[key], actor, led_lock))

        # Start independent perception threads (one single camera connection per car)
        perc_ready_events = []
        for agent in agents:
            ready_evt = threading.Event()
            perc_ready_events.append(ready_evt)
            p_thread = threading.Thread(
                target=run_perception,
                kwargs={
                    "perception_queue": agent.perception_queue,
                    "actor_id": agent.actor_id,
                    "video_port": agent.video_port,
                    "stop_event": STOP_EVENT,
                    "frame_callback": on_perception_frame,
                    "show_window": False,
                    "shared_model": shared_model,
                    "shared_device": shared_device,
                    "model_lock": model_lock,
                    "ready_event": ready_evt,
                },
                daemon=True,
            )
            p_thread.start()
            perception_threads.append(p_thread)

        # Start persistent per-car control & EKF keep-alive threads
        for agent in agents:
            c_thread = threading.Thread(
                target=vehicle_control_worker,
                args=(agent,),
                daemon=True,
            )
            c_thread.start()
            control_threads.append(c_thread)

        # Wait until both control and perception workers report initialized
        for agent in agents:
            agent.ready_event.wait(timeout=15.0)
            if agent.init_error is not None:
                raise RuntimeError(
                    f"{agent.name} failed to initialize: {agent.init_error}"
                )
        for evt in perc_ready_events:
            evt.wait(timeout=20.0)

        # Start single centralized OpenCV GUI thread (localization map + YOLO + lane masks)
        if SHOW_LOCALIZATION_WINDOW or SHOW_YOLO_WINDOWS or SHOW_LANE_WINDOWS:
            _load_map_base_image()
            display_thread = threading.Thread(
                target=display_window_worker, daemon=True
            )
            display_thread.start()

        # Give EKF/GPS & cameras a brief settle window before prompting user
        if STOP_EVENT.wait(1.5):
            return

        # ---------------- MISSION DISPATCH LOOP ----------------
        while not STOP_EVENT.is_set():
            print("\n================ NEW MULTI-VEHICLE MISSION ================")
            print("Both QCars are idling safely. Enter two passenger trips.")

            passengers = get_two_passengers_input(roadmap=roadmap_ref)
            if passengers is None or STOP_EVENT.is_set():
                break

            selected_speed, steering_k = get_speed_selection()
            if selected_speed is None or STOP_EVENT.is_set():
                break

            print("\nComputing closest-car assignment and planning routes...")
            vehicle_states = [
                agent.get_routing_snapshot(roadmap_ref, city_graph) for agent in agents
            ]
            assignment_result = assign_passengers_to_vehicles(
                vehicle_states=vehicle_states,
                passengers=passengers,
                graph=city_graph,
                roadmap=roadmap_ref,
                metric=ASSIGNMENT_DISTANCE_METRIC,
            )
            if assignment_result is None:
                print("Error: Could not find valid paths for both passengers. Try again.")
                continue

            print_assignment_summary(vehicle_states, passengers, assignment_result)

            # Plan full multi-leg routes for each assigned car
            planned_missions = {}
            markers = []
            planning_ok = True
            for v_idx, p_idx, pickup_eval in assignment_result["assignments"]:
                agent = agents[v_idx]
                pax = passengers[p_idx]
                other_hub_nodes = {
                    other.home_node for i, other in enumerate(agents) if i != v_idx
                }
                plan = plan_full_vehicle_mission(
                    pickup_eval=pickup_eval,
                    pickup_coords=pax["pickup"],
                    dropoff_coords=pax["dropoff"],
                    home_hub_target=agent.home_hub_target,
                    graph=city_graph,
                    roadmap=roadmap_ref,
                    return_to_hub=RETURN_TO_HUB,
                    home_edge=agent.home_edge,
                    avoid_hub_nodes=other_hub_nodes,
                )
                if plan is None:
                    print(
                        f"Error: Unable to plan complete mission for {agent.name} "
                        f"-> Passenger {pax['id']}."
                    )
                    planning_ok = False
                    break

                plan["passenger_id"] = pax["id"]
                plan["speed"] = selected_speed
                plan["steering_k"] = steering_k
                planned_missions[v_idx] = plan
                markers.append(
                    {
                        "actor_id": agent.actor_id,
                        "passenger_id": pax["id"],
                        "pickup": pax["pickup"],
                        "dropoff": pax["dropoff"],
                        "pickup_done": False,
                        "dropoff_done": False,
                        "color": agent.trail_color,
                    }
                )
                print(
                    f"[{agent.name}] Planned Routes (Passenger {pax['id']}, "
                    f"speed={selected_speed} m/s, k={steering_k}):\n"
                    f"  Pickup Path : {plan['path_to_pickup']}\n"
                    f"  Dropoff Path: {plan['path_to_dropoff']}\n"
                    f"  Hub Path    : {plan['path_to_hub']}"
                )

            if not planning_ok:
                continue

            set_display_mission_markers(markers)

            # Dispatch both vehicles concurrently
            for v_idx, plan in planned_missions.items():
                agents[v_idx].assign_mission(plan)

            # Wait until both vehicles finish all mission legs
            while not STOP_EVENT.is_set():
                if all(agent.mission_done_event.is_set() for agent in agents):
                    break
                time.sleep(0.1)

            set_display_mission_markers([])
            if not STOP_EVENT.is_set():
                print("\n--- Both vehicles have completed their assigned missions! ---")

    except KeyboardInterrupt:
        print("\nShutdown requested by user (Ctrl+C).")
    finally:
        print("\nShutting down multi-vehicle system...")
        STOP_EVENT.set()
        perception_mod.KILL_THREAD = True

        for t in control_threads:
            t.join(timeout=5.0)
        for t in perception_threads:
            t.join(timeout=5.0)
        if display_thread is not None:
            display_thread.join(timeout=3.0)

        if my_spawns is not None:
            try:
                my_spawns.qlabs.close()
            except Exception:
                pass
        try:
            qlabs.close()
        except Exception:
            pass

        terminate()
        print("Cleanup complete.")


if __name__ == "__main__":
    main()
