# perception_module.py (Modified)
import cv2
import torch
import sys
import time
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors
from pal.products.qcar import QCarCameras
import os

# --- NEW: Import for V2X ---


KILL_THREAD = False
IGNORED_CLASSES = {"cow","traffic_light"}

# --- NEW: V2X Configuration ---
# These are the lights spawned by environment_logic.py


def run_perception(perception_queue, actor_id):
    """
    This function handles the perception pipeline AND V2X data gathering.
    It sends results to a queue.
    """
    print(f"[Perception-{actor_id}] Starting thread...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Join it with the model folder and filename
    MODEL_PATH = os.path.join(script_dir, "model", "best.pt")

    try:
        print(f"[Perception-{actor_id}] Loading model from {MODEL_PATH}")
        print(f"[Perception-{actor_id}] Using device: {device}")
        print(f"[Perception-{actor_id}] Model loaded")

        print(f"[Perception-{actor_id}] QCarCameras opened.")
        print(f"[Perception-{actor_id}] ✅ Connection successful!")
        print("Is Cuda available?", torch.cuda.is_available())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = YOLO(MODEL_PATH).to(device)
        print(f"[Perception-{actor_id}] ✅ Model loaded on '{device}'!")

        # car.possess()
        # print(f"[Perception-{actor_id}] ✅ Attached to QCar #{actor_id}.")
        camera = QCarCameras(
            frameWidth=820, frameHeight=410, frameRate=30, enableLeft=True
        )

        # --- NEW: V2X Setup ---

        # --- END NEW ---

        # Main Detection Loop
        while not KILL_THREAD:
            ok = camera.readAll()
            print(f"[Perception-{actor_id}] Camera read: {ok}")
            if ok:
                image = camera.csiLeft.imageData[:, :]
                results = model(image, device=device, conf=0.7, verbose=False)[0]

                # --- NEW: Bundle perception AND v2x data ---
                detections = []
                for box in results.boxes:
                    class_id = int(box.cls)
                    class_name = model.names[class_id]

                    if str(class_name).lower() in IGNORED_CLASSES:
                        continue

                    x_center, y_center, width, height = box.xywh[0]
                    x_top_left = x_center.item() - (width.item() / 2)
                    y_top_left = y_center.item() - (height.item() / 2)

                    detection_data = {
                        "class": class_name,
                        "width": width.item(),
                        "height": height.item(),
                        "x": x_top_left,
                        "y": y_top_left,
                    }
                    detections.append(detection_data)

                # --- NEW: Get V2X Statuses ---

                # --- NEW: Send bundled data dictionary ---
                output_data = {"detections": detections}

                if not perception_queue.full():
                    perception_queue.put(output_data)
                # --- END NEW ---

                # Optional: still show the annotated image (excluding ignored classes)
                annotated_image = image.copy()
                annotator = Annotator(annotated_image, line_width=2, example=model.names)
                for box in results.boxes:
                    class_id = int(box.cls)
                    class_name = str(model.names[class_id])

                    if class_name.lower() in IGNORED_CLASSES:
                        continue

                    confidence = float(box.conf[0]) if box.conf is not None else 0.0
                    label = f"{class_name} {confidence:.2f}"

                    annotator.box_label(
                        box.xyxy[0].tolist(),
                        label,
                        color=colors(class_id, True),
                    )
                annotated_image = annotator.result()
                window_name = f"YOLO Detection - Car {actor_id}"
                cv2.imshow(window_name, annotated_image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.01)

    except Exception as e:
        print(f"[Perception-{actor_id}] An error occurred: {e}", file=sys.stderr)
    finally:
        print(f"[Perception-{actor_id}] Stopping thread.")
        cv2.destroyAllWindows()
