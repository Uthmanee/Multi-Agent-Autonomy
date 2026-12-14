import os
import queue
import sys
import time

import cv2
import torch
from pal.products.qcar import QCarCameras
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

KILL_THREAD = False
IGNORED_CLASSES = {"cow", "traffic_light"}
DEFAULT_MODEL_FILENAME = "best.pt"


def get_default_model_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, "model", DEFAULT_MODEL_FILENAME)


def load_yolo_model(model_path=None):
    """Load the YOLO model once and return (model, device)."""
    if model_path is None:
        model_path = get_default_model_path()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Perception] Loading YOLO model from {model_path} on '{device}' (CUDA available: {torch.cuda.is_available()})")
    model = YOLO(model_path).to(device)
    print(f"[Perception] Model loaded on '{device}'.")
    return model, device


def _publish_latest(perception_queue, output_data):
    """Put the newest perception bundle into the queue, dropping stale frames if full."""
    while True:
        try:
            perception_queue.put_nowait(output_data)
            return
        except queue.Full:
            try:
                perception_queue.get_nowait()
            except queue.Empty:
                pass


def run_perception(
    perception_queue,
    actor_id,
    video_port=18961,
    stop_event=None,
    frame_callback=None,
    show_window=True,
    shared_model=None,
    shared_device=None,
    model_lock=None,
    ready_event=None,
    conf_threshold=0.7,
):
    """Run the YOLO perception pipeline for a single QCar2 identified by actor_id and video_port.

    Args:
        perception_queue: queue receiving {"detections": [...]} dictionaries.
        actor_id: QCar actor number (e.g., 0 or 1).
        video_port: Base CSI videoPort from MultiAgent/readRobots() (default 18961).
        stop_event: Optional threading.Event used to stop this worker cleanly.
        frame_callback: Optional callable(actor_id, raw_bgr, annotated_bgr) so a
            single OpenCV GUI thread can render all windows safely on Windows.
        show_window: If True and frame_callback is None, displays a cv2 window here.
        shared_model: Optional pre-loaded YOLO model instance shared across cars.
        shared_device: Device string matching shared_model ("cuda" or "cpu").
        model_lock: Optional threading.Lock guarding shared_model inference.
        ready_event: Optional threading.Event set once model & camera are initialized.
        conf_threshold: YOLO confidence threshold (default 0.7).
    """
    print(f"[Perception-{actor_id}] Starting thread (videoPort={video_port})...")
    camera = None
    window_name = f"YOLO Detection - Car {actor_id}"
    logged_first_frame = False

    def should_stop():
        return KILL_THREAD or (stop_event is not None and stop_event.is_set())

    try:
        if shared_model is not None:
            model = shared_model
            device = shared_device or ("cuda" if torch.cuda.is_available() else "cpu")
            print(f"[Perception-{actor_id}] Using shared YOLO model on '{device}'.")
        else:
            model, device = load_yolo_model()

        # On virtual QCar2, enableLeft=True maps to port videoPort + 3 (forward CSI view).
        camera = QCarCameras(
            frameWidth=820,
            frameHeight=410,
            frameRate=30,
            enableLeft=True,
            videoPort=video_port,
        )
        print(f"[Perception-{actor_id}] QCarCameras opened on base videoPort={video_port}.")

        if ready_event is not None:
            ready_event.set()

        while not should_stop():
            ok = camera.readAll()
            # QCarCameras.readAll() returns a list of bool flags (e.g. [True] or [False]).
            if ok and all(ok):
                if not logged_first_frame:
                    print(f"[Perception-{actor_id}] First camera frame received.")
                    logged_first_frame = True

                image = camera.csiLeft.imageData.copy()
                if model_lock is not None:
                    with model_lock:
                        results = model(
                            image, device=device, conf=conf_threshold, verbose=False
                        )[0]
                else:
                    results = model(
                        image, device=device, conf=conf_threshold, verbose=False
                    )[0]

                detections = []
                need_annotation = (frame_callback is not None) or show_window
                annotated_image = image.copy() if need_annotation else None
                annotator = (
                    Annotator(annotated_image, line_width=2, example=model.names)
                    if need_annotation
                    else None
                )

                for box in results.boxes:
                    class_id = int(box.cls)
                    class_name = str(model.names[class_id])

                    if class_name.lower() in IGNORED_CLASSES:
                        continue

                    x_center, y_center, width, height = box.xywh[0]
                    w_val = float(width.item())
                    h_val = float(height.item())
                    x_top_left = float(x_center.item()) - (w_val / 2.0)
                    y_top_left = float(y_center.item()) - (h_val / 2.0)

                    detections.append(
                        {
                            "class": class_name,
                            "width": w_val,
                            "height": h_val,
                            "x": x_top_left,
                            "y": y_top_left,
                        }
                    )

                    if annotator is not None:
                        confidence = float(box.conf[0]) if box.conf is not None else 0.0
                        label = f"{class_name} {confidence:.2f}"
                        annotator.box_label(
                            box.xyxy[0].tolist(),
                            label,
                            color=colors(class_id, True),
                        )

                _publish_latest(perception_queue, {"detections": detections})

                if annotator is not None:
                    annotated_image = annotator.result()

                if frame_callback is not None:
                    frame_callback(actor_id, image, annotated_image)
                elif show_window:
                    cv2.imshow(window_name, annotated_image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            else:
                time.sleep(0.01)

    except Exception as e:
        print(f"[Perception-{actor_id}] An error occurred: {e}", file=sys.stderr)
        if ready_event is not None:
            ready_event.set()
    finally:
        print(f"[Perception-{actor_id}] Stopping thread.")
        if camera is not None:
            try:
                camera.terminate()
            except Exception:
                pass
        if frame_callback is None and show_window:
            try:
                cv2.destroyWindow(window_name)
            except Exception:
                pass
