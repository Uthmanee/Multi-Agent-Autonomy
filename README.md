# Multi-Agent Autonomy

## Overview

This project is an end-to-end **multi-vehicle autonomous driving system** that operates **two QCar 2 digital twins** concurrently in **Quanser Interactive Labs (QLabs)** (1:10 Self-Driving Car Studio environment).

Using Quanser's `MultiAgent` and `readRobots()` architecture alongside calibrated path planning, perception, and vehicle control:

- **Dual-Vehicle Control**: Spawns and controls two QCar 2 vehicles (`Car 0` at Node 10 / SW Taxi Hub and `Car 1` at Node 4 / East lane) on isolated ports, each running independent 100 Hz lateral (Stanley) and longitudinal (PI) trajectory-tracking controllers with EKF/GPS localization.
- **Two-Passenger Closest-Car Dispatch**: Accepts validated pickup and drop-off coordinates for two passengers and dynamically assigns each passenger to the closest QCar (minimizing total pickup distance).
- **Independent Mission Execution**: Each car navigates to its assigned pickup point (`5 s` stop, Blue LED), drives to its assigned drop-off point (`5 s` stop, Orange LED), and returns to its initial position (`Magenta` LED) independently before waiting for the next set of trips.
- **Perception & Safety**: Each car runs YOLO object detection (`model/best.pt`) on its own camera stream for traffic-light compliance, stop/yield signs, pedestrian yielding, and traffic-cone avoidance, combined with inter-vehicle (V2V) proximity yielding and live OpenCV localization/camera views.

## Demo Video

[![Multi-Agent Autonomy Demo](https://img.youtube.com/vi/7HvL69UOwEQ/hqdefault.jpg)](https://youtu.be/7HvL69UOwEQ?si=GhRlQvcINNj8zCFr)

Watch the simulation demo on YouTube: [https://youtu.be/7HvL69UOwEQ](https://youtu.be/7HvL69UOwEQ?si=GhRlQvcINNj8zCFr)

## How to Run

1. Open **Quanser Interactive Labs (QLabs)** in the **Plane / Empty World** (1:10 Self-Driving Car Studio environment) and make sure your Python environment has the Quanser SDK (`qvl`, `pal`, `hal`), `RTMODELS_DIR`, `numpy`, `opencv-python`, `torch`, and `ultralytics` installed (plus Git LFS weights in `model/best.pt`).
2. Run the main script from this folder:
   ```powershell
   python Setup_Real_Scenario_edited.py
   ```
3. When prompted for the virtual QCar type (`1` or `2`), enter **`2`** and press **Enter**.
4. Answer the one-time startup prompts to enable or disable the pedestrian and traffic cone (`y`/`n`, or press **Enter** for default `n`).
5. Wait a few seconds for both QCar 2 real-time models, YOLO perception, and cameras to finish initializing.
6. Enter the pickup and drop-off `x,y` coordinates for **Passenger 1** and **Passenger 2** (or press **Enter** to use the built-in defaults), then select a mission speed (`1`, `1.25`, or `1.5` m/s; default `1`).
   - Coordinates must lie within `±0.1 m` of a road waypoint and outside crosswalks (you can use QLabs' coordinate picker tool to select custom points).
7. Both cars will be assigned automatically based on proximity and begin driving concurrently. After both return to their initial positions, you will be prompted for new passenger trips.
8. Type **`q`** at a prompt or press **`Ctrl+C`** to stop both cars and shut down cleanly.
