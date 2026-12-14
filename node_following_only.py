import sys
import os
import time
import signal
import threading
import multiprocessing
import queue
import numpy as np
import cv2

# --- QLabs & Hardware Imports ---
from qvl.qlabs import QuanserInteractiveLabs
from qvl.real_time import QLabsRealTime
from qvl.qcar2 import QLabsQCar2
from qvl.free_camera import QLabsFreeCamera
from qvl.basic_shape import QLabsBasicShape
from qvl.system import QLabsSystem
from qvl.walls import QLabsWalls
from qvl.qcar_flooring import QLabsQCarFlooring
from qvl.stop_sign import QLabsStopSign
from qvl.yield_sign import QLabsYieldSign
from qvl.roundabout_sign import QLabsRoundaboutSign
from qvl.crosswalk import QLabsCrosswalk
from qvl.traffic_light import QLabsTrafficLight
from qvl.traffic_cone import QLabsTrafficCone

# --- Hardware & Math Imports ---
from pal.products.qcar import QCar, QCarGPS
from pal.utilities.math import wrap_to_pi
from hal.content.qcar_functions import QCarEKF
from custom_roadmap import CustomRoadMap
from perception_module import run_perception

# ===========================
# 1. CONFIGURATION
# ===========================
# This sequence loops the outer track (adjust as needed for specific map nodes)
NODE_SEQUENCE = [
    10,
    2,
    4,
    14,
    16,
    18,
    11,
    12,
    7,
    5,
    3,
    1,
    8,
    23,
    21,
    16,
    17,
    20,
    22,
    9,
    0,
    2,
    4,
    6,
    13,
    19,
    17,
    15,
    6,
    0,
    2,
    4,
    6,
    8,
    10,
]
V_REF = 1.0  # Locked cruise speed
CONTROLLER_RATE = 100  # 100Hz loop
START_DELAY = 2.0  # Time for EKF to stabilize before moving

# Path overlay (debug visualization)
DRAW_PATH_OVERLAY = False
DRAW_ALL_ROADS = False # Draw entire road network
PATH_SAMPLE_STEP = 10  # plot every Nth waypoint
PATH_Z = 0.02
ENABLE_CONE = True
CONE_LOCATION = [-1.962, 2.602, 0.006]
CONE_SCALE = [0.3, 0.3, 0.3]
CAMERA_FRAME_WIDTH = 820
CONE_CENTER_THIRD_MIN_X = CAMERA_FRAME_WIDTH / 3.0
CONE_CENTER_THIRD_MAX_X = 2.0 * CAMERA_FRAME_WIDTH / 3.0
CONE_AVOID_LEFT_STEER = np.deg2rad(18.0)
CONE_AVOID_RIGHT_STEER = np.deg2rad(-18.0)
CONE_AVOID_PHASE_DURATION_S = 1.5
CONE_AVOID_COOLDOWN_S = 1.0
CONE_AVOID_TARGET_SPEED = 0.6

# Initial Pose (Matches Setup_Real_Scenario default)
INITIAL_POS = [-1.205, -0.83, 0.005]
INITIAL_ROT = [0, 0, -44.7]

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
MAP_BASE_IMAGE = None
MAP_WINDOW_INITIALIZED = False
LOCALIZATION_REFRESH_HZ = 20
LATEST_LOCALIZATION_POSE = None
LOCALIZATION_TRAIL_PIXELS = []
LOCALIZATION_POSE_LOCK = threading.Lock()
LOCALIZATION_STOP_EVENT = threading.Event()

KILL_PROGRAM = False


def sig_handler(*args):
    global KILL_PROGRAM
    KILL_PROGRAM = True


signal.signal(signal.SIGINT, sig_handler)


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
    global MAP_WINDOW_INITIALIZED, LOCALIZATION_TRAIL_PIXELS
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
        else:
            last_x, last_y = LOCALIZATION_TRAIL_PIXELS[-1]
            if np.hypot(px - last_x, py - last_y) >= LOCALIZATION_TRAIL_MIN_PIXEL_STEP:
                LOCALIZATION_TRAIL_PIXELS.append((px, py))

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


def publish_localization_pose(x, y, th=None):
    global LATEST_LOCALIZATION_POSE
    if not SHOW_LOCALIZATION_WINDOW:
        return
    with LOCALIZATION_POSE_LOCK:
        LATEST_LOCALIZATION_POSE = (
            float(x),
            float(y),
            None if th is None else float(th),
        )


def localization_window_worker():
    global LOCALIZATION_TRAIL_PIXELS
    LOCALIZATION_TRAIL_PIXELS = []
    period = 1.0 / max(LOCALIZATION_REFRESH_HZ, 1)
    while not LOCALIZATION_STOP_EVENT.is_set():
        pose = None
        with LOCALIZATION_POSE_LOCK:
            pose = LATEST_LOCALIZATION_POSE

        if pose is not None:
            update_localization_window(pose[0], pose[1], pose[2])

        time.sleep(period)

    try:
        cv2.destroyWindow(MAP_WINDOW_NAME)
    except Exception:
        pass
    finally:
        global MAP_WINDOW_INITIALIZED
        MAP_WINDOW_INITIALIZED = False


# ===========================
# 2. CONTROLLERS (From main.py)
# ===========================


class SpeedController:
    """Locked speed controller with anti-surge logic."""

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
    """Dampened Stanley Controller."""

    def __init__(self, waypoints, k=0.4, cyclic=True):
        self.maxSteeringAngle = np.pi / 6
        self.wp = waypoints
        self.N = len(waypoints[0, :])
        self.wpi = 0
        self.k = k
        self.cyclic = cyclic

    def update(self, p, th, speed):
        calc_speed = max(speed, 0.2)

        wp_1 = self.wp[:, np.mod(self.wpi, self.N - 1)]
        wp_2 = self.wp[:, np.mod(self.wpi + 1, self.N - 1)]
        v_seg = wp_2 - wp_1
        v_mag = np.linalg.norm(v_seg)

        v_uv = v_seg / v_mag if v_mag > 0 else np.array([1, 0])
        tangent = np.arctan2(v_uv[1], v_uv[0])
        s = np.dot(p - wp_1, v_uv)

        if abs(s) >= v_mag:
            if self.cyclic or self.wpi < self.N - 2:
                self.wpi += 1

        ep = wp_1 + v_uv * s
        ct = ep - p
        side_dir = wrap_to_pi(np.arctan2(ct[1], ct[0]) - tangent)
        ect = np.linalg.norm(ct) * np.sign(side_dir)
        psi = wrap_to_pi(tangent - th)

        steering = psi + np.arctan2(self.k * ect, calc_speed)
        return np.clip(
            wrap_to_pi(steering), -self.maxSteeringAngle, self.maxSteeringAngle
        )


# ===========================
# 3. ENVIRONMENT SETUP (From Setup_Real_Scenario.py)
# ===========================


def traffic_light_logic(trafficLight1, trafficLight2, trafficLight3, trafficLight4):
    """Cycles traffic lights in a background thread."""
    intersection1Flag = 0
    while not KILL_PROGRAM:
        if intersection1Flag == 0:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_GREEN)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_GREEN)

        if intersection1Flag == 1:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_YELLOW)

        if intersection1Flag == 2:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_GREEN)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_GREEN)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_RED)

        if intersection1Flag == 3:
            trafficLight1.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            trafficLight3.set_color(color=QLabsTrafficLight.COLOR_YELLOW)
            trafficLight2.set_color(color=QLabsTrafficLight.COLOR_RED)
            trafficLight4.set_color(color=QLabsTrafficLight.COLOR_RED)

        intersection1Flag = (intersection1Flag + 1) % 4
        time.sleep(5)


def setup_environment(qlabs, initialPosition, initialOrientation):
    """Full environment setup from Setup_Real_Scenario.py"""

    # Set the Workspace Title
    hSystem = QLabsSystem(qlabs)
    hSystem.set_title_string("Simple Node Follower", waitForConfirmation=True)

    ### Flooring
    x_offset = 0.13
    y_offset = 1.67
    hFloor = QLabsQCarFlooring(qlabs)
    hFloor.spawn_degrees([x_offset, y_offset, 0.001], rotation=[0, 0, -90])

    ### Walls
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

    # Spawn QCar
    car2 = QLabsQCar2(qlabs)
    car2.spawn_id(
        actorNumber=0,
        location=initialPosition,
        rotation=initialOrientation,
        scale=[0.1, 0.1, 0.1],
        configuration=0,
        waitForConfirmation=True,
    )

    # Spawn Cameras
    camera1Loc = [0.15, 1.7, 5]
    camera1Rot = [0, 90, 0]
    camera1 = QLabsFreeCamera(qlabs)
    camera1.spawn_degrees(location=camera1Loc, rotation=camera1Rot)

    # Stop Signs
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

    # Roundabout Signs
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

    # Yield Signs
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

    # Crosswalks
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

    # Splines (Line Guidance)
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
            location=CONE_LOCATION,
            rotation=[0, 0, 0],
            scale=CONE_SCALE,
            configuration=0,
            waitForConfirmation=False,
        )

    # Start Real-Time Model
    rtModel = os.path.normpath(
        os.path.join(os.environ["RTMODELS_DIR"], "QCar2/QCar2_Workspace_studio")
    )
    QLabsRealTime().start_real_time_model(rtModel)

    return car2


def draw_path_overlay(qlabs, waypoints, sample_step=10, z=0.02):
    """Draw a waypoint overlay using small QLabs basic shapes."""
    if waypoints is None or waypoints.size == 0:
        return

    overlay_shape = QLabsBasicShape(qlabs)
    actor_id = 200  # start id for overlay markers

    for i in range(0, waypoints.shape[1], sample_step):
        x = float(waypoints[0, i])
        y = float(waypoints[1, i])
        overlay_shape.spawn_id_degrees(
            actorNumber=actor_id,
            location=[x, y, z],
            rotation=[0, 0, 0],
            scale=[0.03, 0.03, 0.003],
            configuration=0,
            waitForConfirmation=False,
        )
        actor_id += 1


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


# ===========================
# 4. MAIN
# ===========================
def main():
    os.system("cls")
    qlabs = QuanserInteractiveLabs()
    localization_thread = None
    p_proc = None
    LOCALIZATION_STOP_EVENT.clear()

    print("Connecting to QLabs...")
    if not qlabs.open("localhost"):
        print("Unable to connect to QLabs")
        return

    print("Connected. Resetting Environment...")
    qlabs.destroy_all_spawned_actors()
    QLabsRealTime().terminate_all_real_time_models()

    try:
        # 1. Setup Complex Environment (Walls, Signs, etc.)
        car_actor = setup_environment(qlabs, INITIAL_POS, INITIAL_ROT)

        # 2. Setup Traffic Lights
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

        tl_thread = threading.Thread(
            target=traffic_light_logic,
            args=(trafficLight1, trafficLight2, trafficLight3, trafficLight4),
            daemon=True,
        )
        tl_thread.start()

        # 3. Setup Hardware & Pathing (Simpler main.py approach)
        qcar = QCar(readMode=1, frequency=CONTROLLER_RATE)
        gps = QCarGPS(initialPose=INITIAL_POS)
        ekf = QCarEKF(x_0=INITIAL_POS)
        perception_queue = multiprocessing.Queue()
        current_detections = []

        actor_id = 0
        p_proc = multiprocessing.Process(
            target=run_perception,
            args=(
                perception_queue,
                actor_id,
            ),
        )
        p_proc.start()
        time.sleep(2)

        if SHOW_LOCALIZATION_WINDOW:
            _load_map_base_image()
            publish_localization_pose(INITIAL_POS[0], INITIAL_POS[1], None)
            localization_thread = threading.Thread(
                target=localization_window_worker, daemon=True
            )
            localization_thread.start()

        roadmap = CustomRoadMap()
        # ==========================================
        # SEQUENCE VALIDATION CHECK
        # ==========================================
        # 1. Check for Closed Loop (Start must equal End)
        if NODE_SEQUENCE[0] != 10 or NODE_SEQUENCE[-1] != 10:
            print(
                f"\n[ERROR] Invalid Sequence: The path must be a loop that starts and ends at Node 10."
            )
            print(f"  Start Node: {NODE_SEQUENCE[0]}")
            print(f"  End Node:   {NODE_SEQUENCE[-1]}")
            print(
                "  Please ensure the first and last nodes in NODE_SEQUENCE are identical.\n"
            )
            return

        # 2. Check Connectivity (Do edges exist?)
        # Create a set of all valid connections currently in the map
        valid_edges = set()
        for edge in roadmap.edges:
            # Map node objects back to their integer IDs
            from_id = roadmap.nodes.index(edge.fromNode)
            to_id = roadmap.nodes.index(edge.toNode)
            valid_edges.add((from_id, to_id))

        # Verify every step in the user's sequence
        for i in range(len(NODE_SEQUENCE) - 1):
            curr_node = NODE_SEQUENCE[i]
            next_node = NODE_SEQUENCE[i + 1]

            if (curr_node, next_node) not in valid_edges:
                print(f"\n[ERROR] Broken Path Detected!")
                print(
                    f"  There is no defined edge from Node {curr_node} -> Node {next_node}."
                )
                print("  The path planner cannot generate a route for this section.")
                print(
                    "  Check 'edgeConfigs' in custom_roadmap.py or fix your NODE_SEQUENCE.\n"
                )
                return

        # If we pass these checks, proceed to generate path
        print("Sequence validated successfully.")
        waypointSequence = roadmap.generate_path(NODE_SEQUENCE)

        if waypointSequence is None:
            print(f"ERROR: Failed to generate path for sequence {NODE_SEQUENCE}")
            print(
                f"Roadmap has {len(roadmap.nodes)} nodes and {len(roadmap.edges)} edges"
            )
            return

        if DRAW_ALL_ROADS:
            print("Drawing road network overlay...")
            draw_all_roads(qlabs, roadmap, PATH_SAMPLE_STEP, PATH_Z)

        if DRAW_PATH_OVERLAY:
            draw_path_overlay(qlabs, waypointSequence, PATH_SAMPLE_STEP, PATH_Z)

        speed_ctrl = SpeedController()
        steer_ctrl = SteeringController(waypoints=waypointSequence, cyclic=True)
        cone_avoid_active = False
        cone_avoid_start_time = 0.0
        cone_avoid_cooldown_until = 0.0

        print(f"Environment Ready. Following Nodes: {NODE_SEQUENCE}")

        # 4. Main Control Loop
        with qcar, gps:
            t0 = time.time()
            while not KILL_PROGRAM:
                t = time.time() - t0
                dt = 1.0 / CONTROLLER_RATE

                # Read Sensors
                qcar.read()
                if gps.readGPS():
                    y_gps = np.array(
                        [gps.position[0], gps.position[1], gps.orientation[2]]
                    )
                    ekf.update([qcar.motorTach, 0], dt, y_gps, qcar.gyroscope[2])
                else:
                    ekf.update([qcar.motorTach, 0], dt, None, qcar.gyroscope[2])

                x, y, th = ekf.x_hat[0, 0], ekf.x_hat[1, 0], ekf.x_hat[2, 0]
                publish_localization_pose(x, y, th)
                v = qcar.motorTach
                current_time = time.time()

                try:
                    while not perception_queue.empty():
                        data = perception_queue.get_nowait()
                        current_detections = data.get("detections", [])
                except queue.Empty:
                    pass

                # Calculate Steering (Front Axle)
                p_front = np.array([x, y]) + np.array([np.cos(th), np.sin(th)]) * 0.2

                cone_detected_center = False
                for obj in current_detections:
                    if (
                        obj["class"] == "cone"
                        and CONE_CENTER_THIRD_MIN_X < obj["x"] < CONE_CENTER_THIRD_MAX_X
                        and obj["height"] > 75
                        and obj["width"] > 75
                    ):
                        cone_detected_center = True
                        break

                if (
                    ENABLE_CONE
                    and not cone_avoid_active
                    and current_time >= cone_avoid_cooldown_until
                    and cone_detected_center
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
                        cone_avoid_cooldown_until = (
                            current_time + CONE_AVOID_COOLDOWN_S
                        )

                if t >= START_DELAY:
                    target_speed = V_REF
                    if cone_avoid_active:
                        target_speed = min(target_speed, CONE_AVOID_TARGET_SPEED)

                    thr = speed_ctrl.update(v, target_speed, dt)
                    if cone_avoid_active:
                        str_ang = cone_avoid_steer
                    else:
                        str_ang = steer_ctrl.update(p_front, th, v)
                    qcar.write(thr, str_ang)
                else:
                    qcar.write(0, 0)

                time.sleep(dt)
    finally:
        LOCALIZATION_STOP_EVENT.set()
        if localization_thread is not None:
            localization_thread.join(timeout=1.0)
        if p_proc is not None:
            p_proc.terminate()
            p_proc.join(timeout=2.0)
        try:
            cv2.destroyWindow(MAP_WINDOW_NAME)
        except Exception:
            pass
        print("Stopping...")
        QLabsRealTime().terminate_all_real_time_models()
        qlabs.close()


if __name__ == "__main__":
    main()
