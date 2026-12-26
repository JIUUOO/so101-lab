"""Local, single-operator SO-101 dashboard. Run with uv run python tools/dashboard.py."""
import atexit
import base64
import hashlib
import json
import re
import sys
import os
import signal
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock
from types import SimpleNamespace
from uuid import uuid4

import cv2
import gradio as gr
import mujoco
import numpy as np
import pandas as pd
from dotenv import dotenv_values, set_key

from google import genai
from google.genai import types
from serial.tools import list_ports

import experiment

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
CALIBRATION_DIR = ROOT / "calibration"
SCENE = ROOT / "external/mujoco_menagerie/robotstudio_so101/scene.xml"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_JOINTS = list(NAMES[:-1])
JOINT_LABELS = ("Base", "Shoulder", "Elbow", "Wrist pitch", "Wrist roll", "Gripper")
PREVIEW_WIDTH = 840
PREVIEW_HEIGHT = 630
model = mujoco.MjModel.from_xml_path(str(SCENE))
model.vis.global_.offwidth = max(model.vis.global_.offwidth, PREVIEW_WIDTH)
model.vis.global_.offheight = max(model.vis.global_.offheight, PREVIEW_HEIGHT)
data = mujoco.MjData(model)
real_data = mujoco.MjData(model)
preview_data = mujoco.MjData(model)
ghost_options = mujoco.MjvOption()
ghost_options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
ghost_perturb = mujoco.MjvPerturb()
indices = [model.joint(name).qposadr[0] for name in NAMES]
limits = np.rad2deg([model.joint(name).range for name in NAMES])
slider_limits = np.column_stack((np.ceil(limits[:, 0] * 10),
                                 np.floor(limits[:, 1] * 10))) / 10
sign = np.ones(6)
offset = np.zeros(6)
robot = None
connection = None
env_lock = Lock()
sequence_stop = Event()
teaching = False
SEQUENCE_DIR = ROOT / "sequences"
# LeRobot writes P=16 to every motor. The factory default of 32 reduces gravity sag on the
# joints that carry the arm without making the wrist jitter.
HOLDING_P_COEFFICIENT = {"shoulder_lift": 32, "elbow_flex": 32}
# A step is complete when every joint is within tolerance, when the arm stops moving
# (for example, the gripper closes on an object), or when the settle time runs out.
ARRIVAL_TOLERANCE_DEG = 2.0
STALL_WINDOW_S = 0.3
STALL_DEG = 0.5
SETTLE_TIMEOUT_S = 2.0
# A taught grasp records the angle where the jaws touch the object, which holds it with no
# force. Steps marked "grip" command the gripper past that angle so it squeezes.
GRIPPER_SQUEEZE_DEG = 8.0
STEP_HEADERS = ["Pose", "Move (s)", "Hold (s)", "Grip"]
# Initial pose in model degrees: the folded rest pose measured on the oscar arm.
INIT_POSE_DEG = [7, -94, 93, 24.5, -90, -5]
GEMINI_MODEL = "gemini-3.1-flash-lite"
# Gemini can always decline, so an unclear image never moves the arm.
UNKNOWN_BIN = "unknown"
DEFAULT_SORT_PROMPT = ("The wrist camera of a robot arm is looking at one object to sort. "
                       "Each option is the file name of a saved robot motion. Choose the motion "
                       "whose name fits this object. Choose unknown if no object is visible, "
                       "no name fits, or you are not sure.")
EMPTY_SEQUENCE = json.dumps({"calibration_id": None, "poses": {}, "steps": []}, indent=2)


def disconnect():
    global robot, connection, teaching
    connection = None
    teaching = False
    if robot is not None and robot.bus.is_connected:
        robot.disconnect()
    robot = None


atexit.register(disconnect)


def encoder_pose():
    observation = robot.get_observation()
    angles = np.array([observation[name + ".pos"] for name in NAMES])
    # LeRobot reports the jaw opening as a percentage even in degree mode.
    angles[-1] = np.interp(angles[-1], [0, 100], limits[-1])
    return angles


def alignment_file():
    # A new motor calibration changes the meaning of the encoder angles.
    values = [(name, vars(robot.calibration[name])) for name in NAMES]
    key = json.dumps([robot.id, values], sort_keys=True).encode()
    return ROOT / "alignments" / (hashlib.sha256(key).hexdigest() + ".json")


def measured_pose():
    return sign * encoder_pose() + offset


def align_pose(stage, token, mode, samples, *angles):
    check_connection(token, mode)
    if mode != "Real" or not teaching:
        raise gr.Error("Connect the real arm and release torque in Teach first.")
    real = encoder_pose()[:5]
    target = np.asarray(angles[:5])
    if stage == "A":
        return {"token": token, "A": [real.tolist(), target.tolist()]}, "Pose A recorded."
    if samples.get("token") != token or "A" not in samples:
        raise gr.Error("Record pose A for this connection first.")
    first_real, first_target = np.asarray(samples["A"])
    if stage == "B":
        travel = real - first_real
        model_travel = target - first_target
        for name, a, b in zip(NAMES, travel, model_travel):
            if min(abs(a), abs(b)) < 15 or abs(abs(a) - abs(b)) > 5:
                raise gr.Error(f"{name}: move at least 15° from A and match both travels within 5°.")
        direction = np.sign(travel * model_travel)
        bias = (target + first_target - direction * (real + first_real)) / 2
        return {**samples, "B": real.tolist(), "sign": direction.tolist(),
                "offset": bias.tolist()}, "Pose B recorded. Match a third pose to validate."
    if "B" not in samples:
        raise gr.Error("Record pose B first.")
    if np.any(np.minimum(abs(real - first_real), abs(real - samples["B"])) < 5):
        raise gr.Error("Move each arm joint at least 5° away from both recorded poses.")
    residual = samples["sign"] * real + samples["offset"] - target
    report = ", ".join(f"{name} {error:+.1f}°" for name, error in zip(NAMES, residual))
    if np.max(abs(residual)) > 5:
        return samples, "Check the reference poses and retry. Residuals: " + report
    path = alignment_file()
    path.parent.mkdir(exist_ok=True)
    profile = {"sign": samples["sign"], "offset": samples["offset"]}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(profile, indent=2))
    temporary.replace(path)
    sign[:5], offset[:5] = profile["sign"], profile["offset"]
    return {}, "Alignment saved. Validation residuals: " + report


def pose_data():
    return real_data if robot is not None else data


def set_pose(state, radians):
    state.qpos[indices] = radians
    mujoco.mj_forward(model, state)


def joint_path(start, target):
    progress = np.linspace(0, 1, 25)[:, None]
    blend = 3 * progress**2 - 2 * progress**3
    return start + (target - start) * blend


def planned_trail(path):
    points = []
    for angles in path:
        set_pose(preview_data, angles)
        points.append(preview_data.site("gripperframe").xpos.copy())
    return points


def add_trail(scene, points, color, width):
    for start, end in zip(points, points[1:]):
        if np.linalg.norm(end - start) < 1e-6 or scene.ngeom == scene.maxgeom:
            continue
        line = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            line, mujoco.mjtGeom.mjGEOM_LINE,
            np.zeros(3), np.zeros(3), np.eye(3).ravel(),
            np.array(color, dtype=np.float32),
        )
        mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, width, start, end)
        scene.ngeom += 1


def render(camera=-1, trail=(), width=320, height=240, target=None, plan=()):
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        renderer.update_scene(pose_data(), camera=camera)
        scene = renderer.scene
        if target is not None:
            set_pose(preview_data, target)
            first_ghost = scene.ngeom
            # Add only moving geometry so the floor and fixed base are drawn once.
            mujoco.mjv_addGeoms(model, preview_data, ghost_options, ghost_perturb,
                               mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for index in range(first_ghost, scene.ngeom):
                geom = scene.geoms[index]
                geom.rgba[:] = (0.4, 0.65, 1.0, 0.3)
                geom.transparent = 1
        add_trail(scene, plan, (0.55, 0.55, 0.55, 1), 2)
        add_trail(scene, trail, (0, 0.85, 1, 1), 3)
        return renderer.render().copy()


def preview_image(trail=(), target=None, plan=()):
    image = render(trail=trail, width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT,
                   target=target, plan=plan)
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def connect(mode, port, robot_id, source="Sim", *requested_angles):
    global robot, connection
    if calibration_process is not None and calibration_process.poll() is None:
        raise gr.Error("Finish or cancel calibration before connecting.")
    if mode == "Real" and not (port or "").strip():
        raise gr.Error("Select a serial port under Real hardware. Use Refresh ports if needed.")

    disconnect()
    if mode == "Real":
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot = SO101Follower(SO101FollowerConfig(
            port=port, id=robot_id, use_degrees=True,
            calibration_dir=CALIBRATION_DIR if robot_id == "oscar" else None))
        try:
            robot.connect(calibrate=False)
            if not robot.is_calibrated:
                raise gr.Error("Calibrate this arm with LeRobot first.")
            set_holding_gains()
            sign[:] = 1
            offset[:] = 0
            path = alignment_file()
            if path.is_file():
                profile = json.loads(path.read_text())
                sign[:5], offset[:5] = profile["sign"], profile["offset"]
            angles = measured_pose()
            set_pose(real_data, np.deg2rad(angles))
        except Exception:
            disconnect()
            raise
        angles = np.clip(np.round(angles, 1), *slider_limits.T).tolist()
        preview = preview_target(*angles)
    else:
        angles = [gr.skip()] * len(NAMES)
        preview = preview_target(*requested_angles) if requested_angles else preview_image()
    connection = uuid4().hex
    wrist_frame = render("wrist_cam") if source == "Sim" else gr.skip()
    return connection, mode, *angles, preview, None, "", wrist_frame, gr.update(active=mode == "Real")


def set_holding_gains():
    motors = list(HOLDING_P_COEFFICIENT)
    with robot.bus.torque_disabled(motors):
        for name, gain in HOLDING_P_COEFFICIENT.items():
            robot.bus.write("P_Coefficient", name, gain)
        # Hold the present position when torque returns instead of a stale goal.
        positions = robot.bus.sync_read("Present_Position", motors, normalize=False)
        robot.bus.sync_write("Goal_Position", positions, normalize=False)


def check_connection(token, mode):
    # The selected target can change before its disconnect event runs.
    connected_mode = "Real" if robot is not None else "Sim"
    if not token or token != connection or mode != connected_mode:
        raise gr.Error("This session is disconnected. Click Connect / switch, then retry.")


def preview_target(*angles):
    target = np.deg2rad(angles)
    path = joint_path(pose_data().qpos[indices], target)
    return preview_image(target=target, plan=planned_trail(path))


def refresh_real_pose(token, mode, source, *angles):
    if mode != "Real" or not token or token != connection or robot is None:
        return gr.skip(), gr.skip(), gr.skip()
    try:
        observed = np.deg2rad(measured_pose())
    except (OSError, RuntimeError) as error:
        gr.Warning(f"Live pose update stopped. Reconnect the arm to retry. {error}")
        return gr.skip(), gr.skip(), gr.update(active=False)
    if np.max(np.abs(observed - real_data.qpos[indices])) < np.deg2rad(0.2):
        return gr.skip(), gr.skip(), gr.skip()
    set_pose(real_data, observed)
    wrist_frame = render("wrist_cam") if source == "Sim" else gr.skip()
    return preview_target(*angles), wrist_frame, gr.skip()


def drive_real(path, samples, stop, move_s, squeeze_deg):
    # Serial commands run independently of OpenGL rendering and browser delivery.
    target = np.rad2deg(path[-1])
    started = time.monotonic()
    settling = deque()

    def send(goal):
        goal = goal.copy()
        goal[-1] = max(goal[-1] - squeeze_deg, limits[-1][0])
        command = sign * (goal - offset)
        command[-1] = np.interp(command[-1], limits[-1], [0, 100])
        robot.send_action(dict(zip((name + ".pos" for name in NAMES), command.tolist())))

    while not stop.is_set():
        elapsed = time.monotonic() - started
        progress = min(elapsed / move_s, 1)
        blend = 3 * progress**2 - 2 * progress**3
        send(np.rad2deg(path[0] + (path[-1] - path[0]) * blend))
        observed = measured_pose()
        samples.put(np.deg2rad(observed))
        if progress == 1:
            error = observed - target
            if squeeze_deg:
                # A gripping step only needs the jaws to close at least to the taught angle.
                error[-1] = max(error[-1], 0)
            settling.append((elapsed, observed))
            while settling[0][0] < elapsed - STALL_WINDOW_S:
                settling.popleft()
            recent = np.array([pose for _, pose in settling])
            if np.all(np.abs(error) <= ARRIVAL_TOLERANCE_DEG):
                return "reached", error
            if elapsed - move_s >= STALL_WINDOW_S and np.ptp(recent, axis=0).max() < STALL_DEG:
                return "settled", error
            if elapsed - move_s >= SETTLE_TIMEOUT_S:
                return "timed out", error
        stop.wait(max(0, started + elapsed + 1 / 30 - time.monotonic()))
    return "stopped", None


def describe_arrival(status, error):
    if status in ("reached", "stopped"):
        return status
    missed = [f"{label} {value:+.1f}°" for label, value in zip(JOINT_LABELS, error)
              if abs(value) > ARRIVAL_TOLERANCE_DEG]
    return f"{status} ({', '.join(missed)})"


def apply_pose(token, mode, source, speed, *angles):
    check_connection(token, mode)
    if teaching:
        hold_current_pose()
    status, error = yield from move_pose(source, angles, 2 * 100 / speed)
    if status not in ("reached", "stopped"):
        gr.Warning("Pose " + describe_arrival(status, error))


def validate_target(angles, real=False):
    bounds = slider_limits.copy()
    if real:
        # LeRobot's degree mode uses the midpoint of the calibrated encoder range.
        for index, name in enumerate(NAMES[:-1]):
            joint = robot.calibration[name]
            resolution = robot.bus.resolution(robot.bus.motors[name].model)
            half_range = (joint.range_max - joint.range_min) * 180 / (resolution - 1)
            bounds[index] = offset[index] + np.array([-half_range, half_range])
        bounds[-1] = limits[-1]
    for name, angle, (low, high) in zip(NAMES, angles, bounds):
        if not low <= angle <= high:
            mode = "Real calibration" if real else "Sim model"
            raise gr.Error(f"{name}: {angle:.2f}° is outside the {mode} range ({low:.2f}° to {high:.2f}°).")


def move_pose(source, angles, move_s=2, stop=None, grip=False):
    stop = Event() if stop is None else stop
    angles = np.asarray(angles, dtype=float)
    validate_target(angles, real=robot is not None)
    state = pose_data()
    if robot is not None:
        set_pose(state, np.deg2rad(measured_pose()))
    target = np.deg2rad(angles)
    path = joint_path(state.qpos[indices], target)
    plan = planned_trail(path)
    trail = [state.site("gripperframe").xpos.copy()]

    def frame():
        wrist_frame = render("wrist_cam") if source == "Sim" else gr.skip()
        return preview_image(trail, target, plan), wrist_frame

    if robot is None:
        started = time.monotonic()
        for index, pose in enumerate(path[1:], start=1):
            if stop.wait(max(0, started + index * move_s / (len(path) - 1) - time.monotonic())):
                return "stopped", None
            set_pose(state, pose)
            trail.append(state.site("gripperframe").xpos.copy())
            yield frame()
        return "reached", np.zeros(len(NAMES))

    samples = SimpleQueue()
    # Keep a local stop flag so closing a step does not cancel the whole sequence.
    worker_stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        move = executor.submit(drive_real, path, samples, worker_stop, move_s,
                               GRIPPER_SQUEEZE_DEG if grip else 0.0)
        try:
            while not move.done() or not samples.empty():
                if stop.is_set():
                    worker_stop.set()
                received = False
                while True:
                    try:
                        measured = samples.get_nowait()
                    except Empty:
                        break
                    set_pose(state, measured)
                    trail.append(state.site("gripperframe").xpos.copy())
                    received = True
                if received:
                    yield frame()
                time.sleep(1 / 12)
            return move.result()
        finally:
            worker_stop.set()


def hold_current_pose():
    global teaching
    # Set the hold position before restoring torque to avoid a stale goal.
    positions = robot.bus.sync_read("Present_Position", ARM_JOINTS, normalize=False)
    robot.bus.sync_write("Goal_Position", positions, normalize=False)
    if robot.bus.sync_read("Goal_Position", ARM_JOINTS, normalize=False) != positions:
        raise gr.Error("Could not verify the hold position. Torque stays off.")
    robot.bus.enable_torque(ARM_JOINTS)
    teaching = False


def teach(token, mode, enabled):
    global teaching
    check_connection(token, mode)
    if mode != "Real":
        raise gr.Error("Teach requires a connected real arm.")
    if enabled:
        teaching = True
        # The gripper keeps torque so it can be opened and closed with the dashboard buttons.
        robot.bus.disable_torque(ARM_JOINTS)
    elif teaching:
        hold_current_pose()
    status = "Teach active · arm free, gripper on buttons" if teaching else "Holding current pose"
    return status, round(float(encoder_pose()[-1]))


def command_gripper(token, mode, angle):
    check_connection(token, mode)
    if mode != "Real":
        raise gr.Error("Gripper buttons control the real arm.")
    robot.send_action({"gripper.pos": float(np.interp(angle, limits[-1], [0, 100]))})
    return round(angle)


def gripper_on_object():
    # A gripper told to close further than it is has stopped on an object.
    goal = robot.bus.read("Goal_Position", "gripper")
    present = robot.bus.read("Present_Position", "gripper")
    return np.interp(present - goal, [0, 100], [0, np.ptp(limits[-1])]) > ARRIVAL_TOLERANCE_DEG


def read_sequence(text):
    try:
        document = json.loads(text)
        poses = document["poses"]
        steps = document["steps"]
        if not isinstance(poses, dict) or not isinstance(steps, list):
            raise ValueError("Expected a poses object and a steps list.")
        for name, pose in poses.items():
            angles = np.asarray(pose, dtype=float)
            if angles.shape != (6,) or not np.isfinite(angles).all():
                raise ValueError(f"{name}: expected six finite angles.")
        for step in steps:
            torque = np.asarray(step.get("torque_pct", [100] * 6), dtype=float)
            if step["pose"] not in poses:
                raise ValueError("A step refers to an unknown pose.")
            if torque.shape != (6,) or not np.all((torque >= 1) & (torque <= 100)):
                raise ValueError("Each step needs six torque percentages from 1 to 100.")
            if not 0.1 <= float(step.get("move_s", 2)) <= 60:
                raise ValueError("Move time must be between 0.1 and 60 seconds.")
            if not 0 <= float(step.get("hold_s", 0)) <= 60:
                raise ValueError("Hold time must be between 0 and 60 seconds.")
            if not isinstance(step.get("grip", False), bool):
                raise ValueError("grip must be true or false.")
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise gr.Error(f"Invalid sequence: {error}") from error
    return document


def next_pose_name(poses):
    number = len(poses) + 1
    while f"pose_{number}" in poses:
        number += 1
    return f"pose_{number}"


def capture_preset(token, mode, name, text, *torque):
    check_connection(token, mode)
    document = read_sequence(text)
    name = name.strip() or next_pose_name(document["poses"])
    if name in document["poses"]:
        raise gr.Error(f"The pose name {name} is already used.")
    grip = False
    if mode == "Real":
        if document.get("calibration_id") not in (None, robot.id):
            raise gr.Error("This sequence uses a different calibration ID.")
        document["calibration_id"] = robot.id
        grip = bool(gripper_on_object())
    angles = encoder_pose() if mode == "Real" else np.rad2deg(data.qpos[indices])
    document["poses"][name] = angles.round(2).tolist()
    document["steps"].append({"pose": name, "move_s": 2, "hold_s": 0, "grip": grip,
                              "torque_pct": list(torque)})
    result = json.dumps(document, indent=2)
    read_sequence(result)
    return result, ""


def step_table(text):
    try:
        document = read_sequence(text)
    except gr.Error:
        return gr.skip()
    rows = [[step["pose"], float(step.get("move_s", 2)), float(step.get("hold_s", 0)),
             bool(step.get("grip", False))] for step in document["steps"]]
    return pd.DataFrame(rows, columns=STEP_HEADERS)


def edit_steps(rows, text):
    document = read_sequence(text)
    rows = [row for row in rows if str(row[0]).strip()]
    try:
        if len(rows) != len(document["steps"]):
            raise ValueError("Use Capture and Delete to add or remove steps.")
        for step, (pose, move_s, hold_s, grip) in zip(document["steps"], rows):
            if isinstance(grip, str):
                grip = grip.strip().lower() in ("true", "1", "yes")
            step.update(pose=str(pose).strip(), move_s=float(move_s), hold_s=float(hold_s),
                        grip=bool(grip))
        result = json.dumps(document, indent=2)
        read_sequence(result)
    except (ValueError, TypeError, gr.Error) as error:
        gr.Warning(f"Edit not applied. {error}")
        return gr.skip(), step_table(text)
    return result, gr.skip()


def select_step(text, event: gr.SelectData):
    row = event.index[0]
    document = read_sequence(text)
    if not 0 <= row < len(document["steps"]):
        return None, ""
    return row, f"Selected step {row + 1} · {document['steps'][row]['pose']}"


def rearrange_step(change, text, row):
    document = read_sequence(text)
    steps = document["steps"]
    if row is None or not 0 <= row < len(steps):
        raise gr.Error("Select a step in the table first.")
    if change == "delete":
        removed = steps.pop(row)
        if all(step["pose"] != removed["pose"] for step in steps):
            del document["poses"][removed["pose"]]
        row = min(row, len(steps) - 1) if steps else None
    else:
        new_row = row + (-1 if change == "up" else 1)
        if not 0 <= new_row < len(steps):
            return gr.skip(), row, gr.skip()
        steps[row], steps[new_row] = steps[new_row], steps[row]
        row = new_row
    label = "" if row is None else f"Selected step {row + 1} · {steps[row]['pose']}"
    return json.dumps(document, indent=2), row, label


def sequence_file(name):
    if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise gr.Error("Use letters, numbers, underscores or hyphens for the file name.")
    return SEQUENCE_DIR / f"{name}.json"


def save_sequence(name, text):
    document = read_sequence(text)
    path = sequence_file(name)
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n")
    temporary.replace(path)
    return gr.update(choices=sequence_names(), value=name), f"Saved {path.name}"


def sequence_names():
    return sorted(path.stem for path in SEQUENCE_DIR.glob("*.json"))


def load_sequence(name):
    path = sequence_file(name)
    if not path.is_file():
        raise gr.Error("Select a saved sequence.")
    text = path.read_text()
    read_sequence(text)
    return text


def play_sequence(token, mode, source, speed, text):
    check_connection(token, mode)
    document = read_sequence(text)
    if not document["steps"]:
        raise gr.Error("Add at least one step.")
    bus = None
    if mode == "Real":
        if document.get("calibration_id") != robot.id:
            raise gr.Error("The sequence calibration ID must match the connected arm.")
        bus = robot.bus

    poses = document["poses"]
    if bus:
        poses = {name: sign * np.asarray(pose) + offset for name, pose in poses.items()}
    for step in document["steps"]:
        validate_target(poses[step["pose"]], real=mode == "Real")
    if bus and teaching:
        hold_current_pose()

    sequence_stop.clear()
    original = bus.sync_read("Torque_Limit", normalize=False) if bus else {}
    maximum = bus.sync_read("Max_Torque_Limit", normalize=False) if bus else {}
    try:
        for index, step in enumerate(document["steps"], 1):
            if sequence_stop.is_set():
                break
            if bus:
                # Use the volatile limit and respect the arm's existing limits.
                torque = step.get("torque_pct", [100] * 6)
                requested = {name: min(round(float(percent) * 10), original[name], maximum[name])
                             for name, percent in zip(NAMES, torque)}
                bus.sync_write("Torque_Limit", requested, normalize=False)
                if bus.sync_read("Torque_Limit", normalize=False) != requested:
                    raise gr.Error("Could not verify the motor torque limits.")
            label = f"Step {index} · {step['pose']}"
            move_s = float(step.get("move_s", 2)) * 100 / speed
            moving = move_pose(source, poses[step["pose"]], move_s, sequence_stop,
                               step.get("grip", False))
            while True:
                try:
                    preview, wrist = next(moving)
                except StopIteration as finished:
                    status, error = finished.value
                    break
                yield preview, wrist, label
            if status == "stopped":
                break
            print(f"{label}: {describe_arrival(status, error)}", flush=True)
            yield gr.skip(), gr.skip(), f"{label} · {describe_arrival(status, error)}"
            if sequence_stop.wait(float(step.get("hold_s", 0))):
                break
    finally:
        if bus:
            bus.sync_write("Torque_Limit", original, normalize=False)
            if bus.sync_read("Torque_Limit", normalize=False) != original:
                raise gr.Error("Could not restore the previous motor torque limits.")
    status = "Sequence stopped" if sequence_stop.is_set() else "Sequence complete"
    yield gr.skip(), gr.skip(), status


def play_sequence_file(token, mode, source, speed, name):
    # Plays sequences/<name>.json directly, for example a sequence chosen by a classifier.
    yield from play_sequence(token, mode, source, speed, load_sequence(name))


def ports(selected):
    choices = sorted(port.device for port in list_ports.comports())
    if selected and selected not in choices:
        choices.insert(0, selected)
    return gr.update(choices=choices, value=selected or None)


def mac_cameras():
    from AVFoundation import AVCaptureDevice, AVMediaTypeMuxed, AVMediaTypeVideo

    # OpenCV's AVFoundation backend indexes video and muxed devices by unique ID.
    devices = [
        *AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo),
        *AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed),
    ]
    devices.sort(key=lambda device: device.uniqueID())
    return [(device.localizedName().strip(), f"av:{device.uniqueID()}") for device in devices]


def update_repository(discard):
    if robot is not None or (calibration_process is not None and calibration_process.poll() is None):
        return "Disconnect the arm and finish calibration before updating.", False

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=40,
        ).stdout.strip()

    try:
        changes = git("status", "--short", "--untracked-files=no", "--ignore-submodules=dirty")
        if changes and not discard:
            return f"Tracked changes:\n{changes}\n\nCheck Discard tracked changes, then click Pull again.", False

        git("rev-parse", "--verify", "@{upstream}")
        git("fetch")
        current = git("rev-parse", "HEAD")
        upstream = git("rev-parse", "@{upstream}")
        base = git("merge-base", current, upstream)
        if base == upstream:
            return "Already up to date. Local changes and commits were kept.", False
        if base != current:
            return "Local and remote commits have diverged. Resolve them in Git before updating.", False

        if changes:
            # Keep a recovery copy in Git in case the update cannot finish.
            backup = git("stash", "push", "-m", "Before SO-101 dashboard update")
        else:
            backup = ""
        git("merge", "--ff-only", "--no-overwrite-ignore", upstream)
        message = f"Updated to {upstream[:8]}. Restart the dashboard to load the update."
        if backup:
            message += "\nPrevious tracked changes are available in git stash."
        return message, False
    except subprocess.TimeoutExpired:
        return "Git update timed out. Check your connection and try again.", False
    except subprocess.CalledProcessError as error:
        return f"Git update stopped:\n{error.stderr.strip() or error.stdout.strip()}", False


def find_port(before):
    unplugged = set(before) - {port.device for port in list_ports.comports()}
    if len(unplugged) != 1:
        raise gr.Error("Unplug only the arm USB cable and check again.")
    port = unplugged.pop()
    remember("SO101_PORT", port)
    return ports(port), "Port selected. Reconnect the arm USB cable."


calibration_process = None
calibration_terminal = None
calibration_log = ""
calibration_phase = "waiting"
calibration_prompt = ""
CALIBRATION_PROMPTS = {
    "existing": "or type 'c' and press ENTER to run calibration",
    "middle": "Move the joints to the middle of their range of motion",
    "ranges": "Recording positions. Press ENTER to stop",
}
CALIBRATION_HINTS = {
    "waiting": "Waiting for LeRobot…",
    "existing": "Choose whether to redo calibration or reuse the saved file.",
    "middle": "Support the arm, put each joint near the middle of its range, then start recording.",
    "ranges": "Move each joint through both ends of its range. Watch MIN and MAX below, then save. Wrist roll uses the full encoder range.",
}


def calibration_controls():
    return (
        CALIBRATION_HINTS[calibration_phase],
        gr.update(interactive=calibration_phase == "existing"),
        gr.update(interactive=calibration_phase == "existing"),
        gr.update(interactive=calibration_phase == "middle"),
        gr.update(interactive=calibration_phase == "ranges"),
    )


def close_calibration():
    global calibration_terminal
    if calibration_terminal is not None:
        os.close(calibration_terminal)
        calibration_terminal = None


def start_calibration(port, robot_id):
    import pty

    global calibration_process, calibration_terminal, calibration_log, calibration_phase, calibration_prompt
    if not port or not robot_id:
        raise gr.Error("Select a serial port and enter a Calibration ID.")
    if calibration_process is not None and calibration_process.poll() is None:
        raise gr.Error("Calibration is already running.")
    disconnect()
    close_calibration()
    command = [
        str(Path(sys.executable).parent / "lerobot-calibrate"),
        "--robot.type=so101_follower",
        f"--robot.port={port}",
        f"--robot.id={robot_id}",
    ]
    if robot_id == "oscar":
        command.append(f"--robot.calibration_dir={CALIBRATION_DIR}")

    # LeRobot reads Enter from a terminal while recording joint ranges.
    terminal, slave = pty.openpty()
    try:
        calibration_process = subprocess.Popen(command, stdin=slave, stdout=slave, stderr=slave)
    except OSError:
        os.close(terminal)
        raise
    finally:
        os.close(slave)
    calibration_terminal = terminal
    os.set_blocking(terminal, False)
    calibration_log = calibration_prompt = ""
    calibration_phase = "waiting"
    return "Starting calibration…", gr.update(active=True), *calibration_controls()


def poll_calibration():
    global calibration_log, calibration_phase, calibration_prompt
    if calibration_terminal is None:
        return gr.skip(), gr.update(active=False), *calibration_controls()
    while True:
        try:
            chunk = os.read(calibration_terminal, 8192)
        except OSError:
            break
        if not chunk:
            break
        output = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", chunk.decode(errors="replace"))
        calibration_prompt += output
        for phase, prompt in CALIBRATION_PROMPTS.items():
            if prompt in calibration_prompt:
                calibration_phase = phase
        # Retain enough text to detect a prompt split across two reads.
        calibration_prompt = calibration_prompt[-200:]
        calibration_log = (calibration_log + output)[-10000:]
    exit_code = calibration_process.poll()
    if exit_code is not None:
        close_calibration()
        calibration_phase = "waiting"
        status = "Calibration complete." if exit_code == 0 else f"Calibration ended (exit {exit_code})."
        return calibration_log + "\n" + status, gr.update(active=False), status, *calibration_controls()[1:]
    output = calibration_log
    if calibration_phase == "ranges":
        # LeRobot redraws the same table in the terminal. Show only its latest copy.
        tables = re.findall(r"NAME +\|[^\n]*\n(?:[^\n]*\|[^\n]*\n){5}", output)
        if tables:
            output = tables[-1]
    return output, gr.skip(), *calibration_controls()


def advance_calibration(expected_phase, response=""):
    global calibration_phase, calibration_prompt
    if (calibration_phase == expected_phase and calibration_terminal is not None
            and calibration_process.poll() is None):
        os.write(calibration_terminal, (response + "\n").encode())
        calibration_phase = "waiting"
        calibration_prompt = ""
    return calibration_controls()


def cancel_calibration():
    if calibration_process is not None and calibration_process.poll() is None:
        calibration_process.send_signal(signal.SIGINT)


atexit.register(cancel_calibration)


def camera_options(available, selected):
    choices = [("Simulated wrist camera", "Sim"), *available]
    if selected and selected not in [value for _, value in choices]:
        label = f"Camera {selected} (saved)" if selected.isdecimal() else "Saved camera (unavailable)"
        choices.append((label, selected))
    return gr.update(choices=choices, value=selected or "Sim")


def scan_cameras(selected):
    if sys.platform == "darwin":
        available = mac_cameras()
        if selected and selected.isdecimal() and int(selected) < len(available):
            selected = available[int(selected)][1]
        return camera_options(available, selected)

    # Other platforms use the OpenCV device index.
    candidates = set(range(6))
    if selected and selected.isdecimal():
        candidates.add(int(selected))

    available = []
    for index in sorted(candidates):
        camera = cv2.VideoCapture(index)
        try:
            if camera.isOpened():
                available.append((f"Camera {index}", str(index)))
        finally:
            camera.release()
    return camera_options(available, selected)


camera_lock = Lock()
live_camera = None
live_source = None


def close_camera():
    global live_camera, live_source
    if live_camera is not None:
        live_camera.release()
    live_camera = live_source = None


def stop_camera():
    with camera_lock:
        close_camera()


atexit.register(stop_camera)


def open_camera(source):
    if sys.platform == "darwin" and source.startswith("av:"):
        for index, (_, device_id) in enumerate(mac_cameras()):
            if device_id == source:
                camera = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
                break
        else:
            raise gr.Error("This camera is disconnected. Refresh the camera list.")
    else:
        camera = cv2.VideoCapture(int(source))
    return camera


def camera_frame(source):
    global live_camera, live_source
    with camera_lock:
        if source != live_source or live_camera is None:
            close_camera()
            live_camera = open_camera(source)
            live_source = source
        ok, image = live_camera.read()
        if not ok:
            close_camera()
            raise gr.Error("Could not read the selected camera. Refresh the camera list.")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def capture(source):
    if source == "Sim":
        return render("wrist_cam")
    if not source:
        raise gr.Error("Select a camera first.")
    return camera_frame(source)


def update_live_camera(source):
    stop_camera()
    wrist_frame = render("wrist_cam") if source == "Sim" else None
    return gr.update(active=bool(source and source != "Sim")), wrist_frame


def live_frame(source):
    if not source or source == "Sim":
        return gr.skip(), gr.update(active=False)
    try:
        return camera_frame(source), gr.skip()
    except (gr.Error, cv2.error):
        stop_camera()
        gr.Warning("Live camera stopped. Click Refresh cameras to retry.")
        return gr.skip(), gr.update(active=False)


def remember(name, value):
    with env_lock:
        ENV_FILE.touch(mode=0o600, exist_ok=True)
        ENV_FILE.chmod(0o600)
        set_key(ENV_FILE, name, "" if value is None else str(value))


def saved_settings():
    return dotenv_values(ENV_FILE, interpolate=False)


def saved_angles(settings):
    angles = []
    for name, (low, high) in zip(NAMES, slider_limits):
        try:
            angle = float(settings.get(f"SO101_{name.upper()}_DEG") or 0)
        except ValueError:
            angle = 0
        angles.append(float(np.clip(angle, low, high)) if np.isfinite(angle) else 0)
    return angles


def save_gemini_key(key):
    key = key.strip()
    if not key or any(character.isspace() for character in key):
        raise gr.Error("Enter a valid Gemini API key.")
    remember("GEMINI_API_KEY", key)
    return "", "Saved locally."


def ask_gemini(contents, config=None):
    key = saved_settings().get("GEMINI_API_KEY")
    if not key:
        raise gr.Error("Save a Gemini API key under Gemini settings first.")
    with genai.Client(api_key=key) as client:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
    return response.text


def analyze(image, prompt):
    if image is None:
        raise gr.Error("Capture a wrist image first.")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    photo = types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")
    return ask_gemini([photo, prompt])


def choose_bin(image, prompt, bins):
    _, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    photo = types.Part.from_bytes(data=png.tobytes(), mime_type="image/png")
    # The enum response limits the answer to one bin name or unknown.
    config = types.GenerateContentConfig(
        temperature=0, response_mime_type="text/x.enum",
        response_schema={"type": "STRING", "enum": [*bins, UNKNOWN_BIN]})
    return ask_gemini([photo, f"{prompt}\nOptions: {', '.join(bins)}"], config).strip()


def sort_object(token, mode, source, speed, prompt, look_sequence, move=True):
    check_connection(token, mode)
    if mode == "Real" and source == "Sim":
        raise gr.Error("Select the physical wrist camera under Wrist camera. "
                       "The simulated camera cannot see real objects.")
    # Every saved sequence except the look pose is a candidate, judged by its file name.
    bins = [name for name in sequence_names() if name != look_sequence]
    if not bins:
        raise gr.Error("Save at least one sequence named after its object, for example plastic.")
    if look_sequence and not sequence_file(look_sequence).is_file():
        raise gr.Error(f"No saved sequence named {look_sequence}. Click Refresh files.")
    sequence_stop.clear()
    if look_sequence:
        for preview, live, status in play_sequence_file(token, mode, source, speed, look_sequence):
            yield preview, live, f"Look · {status}", gr.skip(), gr.skip()
        if sequence_stop.is_set():
            return
    image = capture(source)
    yield gr.skip(), gr.skip(), "Asking Gemini…", image, ""
    started = time.monotonic()
    choice = choose_bin(image, prompt, bins)
    decision = f"{choice} · {time.monotonic() - started:.1f} s · options: {', '.join(bins)}"
    print(f"Sorting: Gemini chose {decision}", flush=True)
    if choice not in bins:
        yield gr.skip(), gr.skip(), f"Gemini answered {choice}. The arm stays still.", gr.skip(), decision
        return
    if not move or sequence_stop.is_set():
        yield gr.skip(), gr.skip(), f"Classified as {choice}. The arm did not move.", gr.skip(), decision
        return
    for preview, live, status in play_sequence_file(token, mode, source, speed, choice):
        yield preview, live, f"{choice} · {status}", gr.skip(), decision


def refresh_look_choices(look_sequence):
    names = sequence_names()
    return gr.update(choices=[("None", ""), *names], value=look_sequence if look_sequence in names else "")


# Gradio can briefly mark the preview pending before the queue reports
# show_progress="hidden". Keep its canvas visible throughout that transition.
PREVIEW_CSS = """
#simulation-preview .html-container.pending {
    opacity: 1;
}
#simulation-preview [data-testid="status-tracker"]:not(:has(.error, .validation-error)) {
    display: none;
}
/* Mark the main workflow sections with the primary button color. */
.workflow-section {
    border: 2px solid var(--color-accent) !important;
}
"""

mujoco.mj_forward(model, data)
with gr.Blocks(title="SO-101 Lab") as app:
    gr.Markdown("# SO-101 Lab")
    with gr.Accordion("Repository update", open=False):
        discard_changes = gr.Checkbox(label="Discard tracked changes (keep a Git stash backup)")
        pull = gr.Button("Pull latest changes")
        update_status = gr.Textbox(label="Update status", interactive=False, lines=4)
    token = gr.State()
    with gr.Row():
        mode = gr.Radio(["Sim", "Real"], value="Sim", label="Target")
        status = gr.Textbox(label="Connected to", value="Disconnected", interactive=False)
        start = gr.Button("Connect / switch")
        stop = gr.Button("Disconnect")
    with gr.Accordion("Real hardware", open=False):
        port = gr.Dropdown(label="Serial port", allow_custom_value=True)
        refresh_ports = gr.Button("Refresh ports")
        robot_id = gr.Textbox(label="Calibration ID", value="oscar")
        with gr.Accordion("Find port and calibrate", open=False):
            saved_ports = gr.State([])
            remember_ports = gr.Button("1. Start port detection")
            check_port = gr.Button("2. Check after unplugging USB")
            port_hint = gr.Textbox(interactive=False, label="Port detection")
            calibrate = gr.Button("Start calibration")
            calibration_output = gr.Textbox(label="LeRobot calibration", lines=8, interactive=False)
            calibration_hint = gr.Markdown()
            with gr.Row():
                redo_calibration = gr.Button("Redo calibration", interactive=False)
                reuse_calibration = gr.Button("Use saved calibration", interactive=False)
            with gr.Row():
                record_ranges = gr.Button("Record middle position and start range sweep", interactive=False)
                save_ranges = gr.Button("Finish range sweep and save", interactive=False)
            cancel = gr.Button("Cancel calibration")
            calibration_timer = gr.Timer(0.5, active=False)
    with gr.Row():
        with gr.Column():
            sliders = []
            for index, (name, (low, high)) in enumerate(zip(JOINT_LABELS, slider_limits), 1):
                sliders.append(gr.Slider(float(low), float(high), step=0.1,
                                         value=0, label=f"{index} · {name} (°)"))
            apply = gr.Button("Apply pose", variant="primary")
            with gr.Row():
                init_pose = gr.Button("Init pose")
                restore_pose = gr.Button("Restore saved angles")
        with gr.Column():
            gr.Markdown("Solid: current · Blue: target · Gray: planned · Cyan: traveled")
            preview = gr.HTML(
                elem_id="simulation-preview",
                html_template=(
                    f'<canvas width="{PREVIEW_WIDTH}" height="{PREVIEW_HEIGHT}" '
                    'aria-label="Simulation"></canvas>'
                ),
                # Render at 2x resolution for a sharper preview on high-DPI displays.
                css_template="canvas { display: block; width: 100%; max-width: 420px; height: auto; margin: 0 auto; }",
                js_on_load="""
                    const canvas = element.querySelector("canvas");
                    const context = canvas.getContext("2d");

                    async function drawFrame() {
                        const source = props.value;
                        if (!source) {
                            context.clearRect(0, 0, canvas.width, canvas.height);
                            return;
                        }
                        // Keep the current pixels until the next frame is decoded.
                        const frame = new Image();
                        frame.src = source;
                        await frame.decode();
                        if (props.value === source) {
                            context.drawImage(frame, 0, 0, canvas.width, canvas.height);
                        }
                    }

                    watch("value", drawFrame);
                    drawFrame();
                """,
            )
            with gr.Row():
                camera_source = gr.Dropdown(label="Wrist camera", choices=[("Simulated wrist camera", "Sim")], value="Sim")
                refresh_cameras = gr.Button("Refresh cameras")
            live_wrist = gr.Image(label="Live wrist camera", interactive=False, streaming=True)
    camera_timer = gr.Timer(0.1, active=False)
    with gr.Accordion("Teach and replay", open=False, elem_classes="workflow-section"):
        with gr.Row():
            teach_on = gr.Button("Teach · release torque")
            teach_off = gr.Button("Hold current pose")
        sequence_status = gr.Textbox(label="Sequence status", interactive=False)
        with gr.Accordion("Sim ↔ Real alignment", open=False):
            gr.Markdown("Release torque, position the arm, then match the blue target with the main sliders. "
                        "Record A and B with at least 15° of travel per arm joint. "
                        "Match a third pose to check the fit before saving. The gripper is excluded.")
            alignment_samples = gr.State({})
            with gr.Row():
                alignment_buttons = [gr.Button(label) for label in
                                     ("Record A", "Record B", "Validate and save")]
            alignment_status = gr.Textbox(label="Alignment result", interactive=False)
        with gr.Row():
            gripper_open = gr.Button("Open gripper")
            gripper_close = gr.Button("Close gripper")
            gripper_angle = gr.Slider(float(limits[-1][0]), float(limits[-1][1]), step=1, value=0,
                                      label="Gripper (°)")
        with gr.Row():
            preset_name = gr.Textbox(label="Pose name", placeholder="Automatic: pose_1, pose_2, …")
            capture_step = gr.Button("Capture pose and append step", variant="primary")
        gr.Markdown("Grip is checked automatically when the closed gripper stops on an object. "
                    "Edit Move, Hold, and Grip in the table. Select a row to move or delete it.")
        steps_table = gr.Dataframe(
            value=pd.DataFrame([], columns=STEP_HEADERS), headers=STEP_HEADERS,
            datatype=["str", "number", "number", "bool"], type="array",
            interactive=True, show_row_numbers=True, label="Steps")
        selected_step = gr.State(None)
        with gr.Row():
            selected_label = gr.Markdown()
            step_up = gr.Button("Move up")
            step_down = gr.Button("Move down")
            step_delete = gr.Button("Delete step", variant="stop")
        with gr.Row():
            sequence_name = gr.Dropdown(choices=sequence_names(), allow_custom_value=True,
                                        label="Sequence file name")
            save_steps = gr.Button("Save")
            load_steps = gr.Button("Load")
        with gr.Row():
            playback_speed = gr.Slider(10, 100, value=100, step=5, label="Playback speed (%)")
            play_steps = gr.Button("Play steps above", variant="primary")
            play_file = gr.Button("Play saved file by name")
            stop_steps = gr.Button("Stop sequence")
        with gr.Accordion("Advanced: torque limits for new steps", open=False):
            with gr.Row():
                torque_limits = [
                    gr.Number(label=f"{index} · {name} torque %", value=100,
                              minimum=1, maximum=100, precision=0)
                    for index, name in enumerate(JOINT_LABELS, 1)
                ]
        with gr.Accordion("Advanced: sequence JSON", open=False):
            sequence_text = gr.Code(value=EMPTY_SEQUENCE, language="json", label="Sequence")

    with gr.Accordion("AI sorting", open=False, elem_classes="workflow-section"):
        gr.Markdown("Gemini looks at the wrist camera and picks the saved sequence whose file name fits "
                    "the object, then the arm plays it. Name each sequence after its object or bin, "
                    "for example `plastic` and `paper`. If no name fits, the arm stays still.")
        with gr.Row():
            look_sequence = gr.Dropdown(choices=[("None", ""), *sequence_names()], value="",
                                        label="Look pose before capture (optional)")
            refresh_bins = gr.Button("Refresh files")
        sort_prompt = gr.Textbox(label="Sorting prompt", value=DEFAULT_SORT_PROMPT, lines=2)
        with gr.Row():
            classify_only = gr.Button("Classify only")
            classify_and_sort = gr.Button("Classify and sort", variant="primary")
            stop_sorting = gr.Button("Stop")
        sort_status = gr.Textbox(label="Sorting status", interactive=False)
        with gr.Row():
            sort_snapshot = gr.Image(label="Image sent to Gemini", interactive=False)
            sort_decision = gr.Textbox(label="Gemini choice · response time · options", interactive=False)

    wrist = gr.Image(label="Wrist snapshot", type="pil", interactive=False)
    snap = gr.Button("Capture wrist image")
    with gr.Accordion("Gemini settings", open=False):
        gemini_key = gr.Textbox(label="Gemini API key", type="password")
        save_key = gr.Button("Save API key")
        key_status = gr.Textbox(label="Status", interactive=False)
    prompt = gr.Textbox(label="Prompt", value="Describe what the wrist camera sees.")
    run = gr.Button("Send snapshot and prompt to Gemini")
    result = gr.Textbox(label="Result", interactive=False)

    # Serialize hardware events and reject commands left over from an old connection.
    queue = dict(concurrency_id="arm", concurrency_limit=1)
    pull.click(update_repository, discard_changes, [update_status, discard_changes],
               api_visibility="private", **queue)
    teach_on.click(partial(teach, enabled=True), [token, mode], [sequence_status, gripper_angle], **queue)
    teach_off.click(partial(teach, enabled=False), [token, mode], [sequence_status, gripper_angle], **queue)
    for stage, button in zip(("A", "B", "validate"), alignment_buttons):
        button.click(partial(align_pose, stage), [token, mode, alignment_samples, *sliders],
                     [alignment_samples, alignment_status], **queue)
    gripper_open.click(partial(command_gripper, angle=float(limits[-1][1])), [token, mode],
                       gripper_angle, **queue)
    gripper_close.click(partial(command_gripper, angle=float(limits[-1][0])), [token, mode],
                        gripper_angle, **queue)
    gripper_angle.release(command_gripper, [token, mode, gripper_angle], gripper_angle, **queue)
    capture_step.click(capture_preset, [token, mode, preset_name, sequence_text, *torque_limits],
                       [sequence_text, preset_name], **queue)
    sequence_text.change(step_table, sequence_text, steps_table, show_progress="hidden")
    steps_table.input(edit_steps, [steps_table, sequence_text], [sequence_text, steps_table],
                      trigger_mode="always_last", show_progress="hidden")
    steps_table.select(select_step, sequence_text, [selected_step, selected_label])
    for change, button in (("up", step_up), ("down", step_down), ("delete", step_delete)):
        button.click(partial(rearrange_step, change), [sequence_text, selected_step],
                     [sequence_text, selected_step, selected_label])
    save_steps.click(save_sequence, [sequence_name, sequence_text], [sequence_name, sequence_status], **queue)
    load_steps.click(load_sequence, sequence_name, sequence_text, **queue)
    play_steps.click(play_sequence, [token, mode, camera_source, playback_speed, sequence_text],
                     [preview, live_wrist, sequence_status], show_progress="hidden", **queue)
    play_file.click(play_sequence_file, [token, mode, camera_source, playback_speed, sequence_name],
                    [preview, live_wrist, sequence_status], show_progress="hidden",
                    api_name="play_sequence_file", **queue)
    stop_steps.click(sequence_stop.set, queue=False)
    sort_inputs = [token, mode, camera_source, playback_speed, sort_prompt, look_sequence]
    sort_outputs = [preview, live_wrist, sort_status, sort_snapshot, sort_decision]
    classify_only.click(partial(sort_object, move=False), sort_inputs, sort_outputs,
                        show_progress="hidden", **queue)
    classify_and_sort.click(sort_object, sort_inputs, sort_outputs, show_progress="hidden",
                            api_name="sort_object", **queue)
    stop_sorting.click(sequence_stop.set, queue=False)
    refresh_bins.click(refresh_look_choices, look_sequence, look_sequence)
    real_timer = gr.Timer(0.25, active=False)
    outputs = [token, status, *sliders, preview, wrist, result]
    start.click(connect, [mode, port, robot_id, camera_source, *sliders],
                [*outputs, live_wrist, real_timer], **queue)
    def clear_connection():
        disconnect()
        return None, "Disconnected", *([gr.skip()] * len(NAMES)), preview_image(), None, "", gr.update(active=False)

    def select_target(target):
        cleared = clear_connection()
        remember("SO101_TARGET", target)
        return cleared

    def restore_settings():
        settings = saved_settings()
        target = settings.get("SO101_TARGET")
        source = settings.get("SO101_CAMERA") or "Sim"
        return (
            target if target in ("Sim", "Real") else "Sim",
            ports(settings.get("SO101_PORT")),
            settings.get("SO101_ROBOT_ID", "oscar"),
            scan_cameras(source) if sys.platform == "darwin" else camera_options([], source),
            settings.get("SO101_PROMPT", "Describe what the wrist camera sees."),
            *saved_angles(settings),
        )

    app.load(restore_settings, outputs=[mode, port, robot_id, camera_source, prompt, *sliders]).success(
        preview_target, sliders, preview, show_progress="hidden", **queue
    )
    remember_ports.click(
        lambda: ([port.device for port in list_ports.comports()], "Unplug the arm USB cable, then click Check."),
        outputs=[saved_ports, port_hint], **queue,
    )
    check_port.click(find_port, saved_ports, [port, port_hint], **queue)
    calibration_buttons = [calibration_hint, redo_calibration, reuse_calibration,
                           record_ranges, save_ranges]
    calibration_outputs = [calibration_output, calibration_timer, *calibration_buttons]
    calibrate.click(start_calibration, [port, robot_id], calibration_outputs, **queue)
    calibration_timer.tick(poll_calibration, outputs=calibration_outputs, show_progress="hidden", **queue)
    redo_calibration.click(partial(advance_calibration, "existing", "c"), outputs=calibration_buttons, **queue)
    reuse_calibration.click(partial(advance_calibration, "existing"), outputs=calibration_buttons, **queue)
    record_ranges.click(partial(advance_calibration, "middle"), outputs=calibration_buttons, **queue)
    save_ranges.click(partial(advance_calibration, "ranges"), outputs=calibration_buttons, **queue)
    cancel.click(cancel_calibration, **queue)
    refresh_ports.click(ports, port, port)
    refresh_cameras.click(scan_cameras, camera_source, camera_source, **queue).success(
        update_live_camera, camera_source, [camera_timer, live_wrist], show_progress="hidden"
    )
    # Init pose only sets the sliders. Apply pose moves the arm.
    init_pose.click(lambda: INIT_POSE_DEG, outputs=sliders, **queue).success(
        preview_target, sliders, preview, show_progress="hidden", **queue
    )
    restore_pose.click(lambda: saved_angles(saved_settings()), outputs=sliders, **queue).success(
        preview_target, sliders, preview, show_progress="hidden", **queue
    )

    # Save user edits only. Reading the arm on connect can update the sliders.
    for component, name in (
        (port, "SO101_PORT"), (robot_id, "SO101_ROBOT_ID"),
        (camera_source, "SO101_CAMERA"), (prompt, "SO101_PROMPT"),
    ):
        component.input(partial(remember, name), component,
                        trigger_mode="always_last", show_progress="hidden", api_visibility="private")
    for slider, name in zip(sliders, NAMES):
        slider.input(partial(remember, f"SO101_{name.upper()}_DEG"), slider,
                     trigger_mode="always_last", show_progress="hidden", api_visibility="private")


    gr.on([slider.input for slider in sliders], preview_target, sliders, preview,
          trigger_mode="always_last", show_progress="hidden", **queue)
    stop.click(clear_connection, outputs=[*outputs, real_timer], **queue)
    mode.input(select_target, mode, outputs=[*outputs, real_timer], **queue)
    apply.click(apply_pose, [token, mode, camera_source, playback_speed, *sliders],
                [preview, live_wrist], show_progress="hidden", show_progress_on=[], **queue)
    real_timer.tick(refresh_real_pose, [token, mode, camera_source, *sliders],
                    [preview, live_wrist, real_timer], show_progress="hidden", **queue)
    camera_source.change(update_live_camera, camera_source, [camera_timer, live_wrist],
                         show_progress="hidden", **queue)
    camera_timer.tick(live_frame, camera_source, [live_wrist, camera_timer], show_progress="hidden")
    app.unload(stop_camera)
    snap.click(capture, camera_source, wrist, **queue)
    save_key.click(save_gemini_key, gemini_key, [gemini_key, key_status],
                   api_visibility="private")
    run.click(analyze, [wrist, prompt], result)



def experiment_session():
    if connection is None:
        raise gr.Error("Connect Sim or Real on the Home page first.")
    return connection, "Real" if robot is not None else "Sim"


def current_angles():
    if robot is None:
        return np.rad2deg(data.qpos[indices])
    angles = measured_pose()
    set_pose(real_data, np.deg2rad(angles))
    return angles


def mirrored_angles():
    # The MuJoCo mirror follows every move, so reading it never touches the serial bus.
    return np.rad2deg(pose_data().qpos[indices])


def end_teaching():
    if teaching:
        hold_current_pose()


# Experiments live on their own page and reuse this connection, camera, and motion code.
with app.route("Experiment", "/experiment"):
    experiment.build_page(SimpleNamespace(
        session=experiment_session, angles=current_angles, mirror=mirrored_angles,
        hold=end_teaching,
        camera=lambda: saved_settings().get("SO101_CAMERA") or "Sim", capture=capture,
        play=play_sequence_file, move=move_pose, stop=sequence_stop, init_pose=INIT_POSE_DEG))

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", share=False, show_error=True, css=PREVIEW_CSS)
