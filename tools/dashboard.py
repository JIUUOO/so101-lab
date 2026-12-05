"""Local, single-operator SO-101 dashboard. Run with uv run python tools/dashboard.py."""
import atexit
import base64
import sys
import os
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock
from uuid import uuid4

import cv2
import gradio as gr
import mujoco
import numpy as np
from dotenv import dotenv_values, set_key

from google import genai
from google.genai import types
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
CALIBRATION_DIR = ROOT / "calibration"
SCENE = ROOT / "external/mujoco_menagerie/robotstudio_so101/scene.xml"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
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
robot = None
connection = None
env_lock = Lock()


def disconnect():
    global robot, connection
    connection = None
    if robot is not None and robot.bus.is_connected:
        robot.disconnect()
    robot = None


atexit.register(disconnect)


def measured_pose():
    observation = robot.get_observation()
    angles = np.array([observation[name + ".pos"] for name in NAMES])
    # LeRobot reports the jaw opening as a percentage even in degree mode.
    angles[-1] = np.interp(angles[-1], [0, 100], limits[-1])
    return angles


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
            port=port, id=robot_id, use_degrees=True, max_relative_target=3.0,
            calibration_dir=CALIBRATION_DIR if robot_id == "oscar" else None))
        try:
            robot.connect(calibrate=False)
            if not robot.is_calibrated:
                raise gr.Error("Calibrate this arm with LeRobot first.")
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


def drive_real(path, samples, stop):
    # Serial commands run independently of OpenGL rendering and browser delivery.
    target = np.rad2deg(path[-1])
    started = time.monotonic()
    while not stop.is_set():
        elapsed = time.monotonic() - started
        progress = min(elapsed / 2, 1)
        blend = 3 * progress**2 - 2 * progress**3
        command = np.rad2deg(path[0] + (path[-1] - path[0]) * blend)
        command[-1] = np.interp(command[-1], limits[-1], [0, 100])
        action = dict(zip((name + ".pos" for name in NAMES), command.tolist()))
        robot.send_action(action)
        observed = measured_pose()
        samples.put(np.deg2rad(observed))
        if progress == 1 and np.max(np.abs(observed - target)) < 3:
            return
        if elapsed >= 12:
            raise gr.Error("The arm did not reach the requested pose.")
        stop.wait(max(0, started + elapsed + 1 / 30 - time.monotonic()))


def apply_pose(token, mode, source, *angles):
    check_connection(token, mode)
    angles = np.asarray(angles, dtype=float)
    if not np.all((angles >= slider_limits[:, 0]) & (angles <= slider_limits[:, 1])):
        raise gr.Error("Set all six angles within the slider limits.")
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
            time.sleep(max(0, started + index / 12 - time.monotonic()))
            set_pose(state, pose)
            trail.append(state.site("gripperframe").xpos.copy())
            yield frame()
        return

    samples = SimpleQueue()
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        move = executor.submit(drive_real, path, samples, stop)
        try:
            while not move.done() or not samples.empty():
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
            move.result()
        finally:
            stop.set()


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


def close_calibration():
    global calibration_terminal
    if calibration_terminal is not None:
        os.close(calibration_terminal)
        calibration_terminal = None


def start_calibration(port, robot_id):
    import pty

    global calibration_process, calibration_terminal, calibration_log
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
    calibration_log = ""
    return "Starting calibration…", gr.update(active=True)


def poll_calibration():
    global calibration_log
    if calibration_terminal is None:
        return gr.skip(), gr.update(active=False)
    while True:
        try:
            chunk = os.read(calibration_terminal, 8192)
        except BlockingIOError:
            break
        except OSError:
            break
        if not chunk:
            break
        calibration_log = (calibration_log + chunk.decode(errors="replace"))[-10000:]
    exit_code = calibration_process.poll()
    if exit_code is not None:
        close_calibration()
        status = "Calibration saved." if exit_code == 0 else f"Calibration ended (exit {exit_code})."
        return calibration_log + "\n" + status, gr.update(active=False)
    return calibration_log, gr.skip()


def advance_calibration():
    if calibration_terminal is not None and calibration_process.poll() is None:
        os.write(calibration_terminal, b"\n")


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


def analyze(image, prompt):
    if image is None:
        raise gr.Error("Capture a wrist image first.")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    photo = types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")
    key = saved_settings().get("GEMINI_API_KEY")
    with genai.Client(api_key=key) as client:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=[photo, prompt],
        )
    return response.text


# Gradio can briefly mark the preview pending before the queue reports
# show_progress="hidden". Keep its canvas visible throughout that transition.
PREVIEW_CSS = """
#simulation-preview .html-container.pending {
    opacity: 1;
}
#simulation-preview [data-testid="status-tracker"]:not(:has(.error, .validation-error)) {
    display: none;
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
            advance = gr.Button("Enter / continue")
            cancel = gr.Button("Cancel calibration")
            calibration_timer = gr.Timer(0.5, active=False)
    with gr.Row():
        with gr.Column():
            sliders = []
            for index, (name, (low, high)) in enumerate(zip(JOINT_LABELS, slider_limits), 1):
                sliders.append(gr.Slider(float(low), float(high), step=0.1,
                                         value=0, label=f"{index} · {name} (°)"))
            apply = gr.Button("Apply pose", variant="primary")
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
    calibrate.click(start_calibration, [port, robot_id], [calibration_output, calibration_timer], **queue)
    calibration_timer.tick(poll_calibration, outputs=[calibration_output, calibration_timer],
                           show_progress="hidden", **queue)
    advance.click(advance_calibration, **queue)
    cancel.click(cancel_calibration, **queue)
    refresh_ports.click(ports, port, port)
    refresh_cameras.click(scan_cameras, camera_source, camera_source, **queue).success(
        update_live_camera, camera_source, [camera_timer, live_wrist], show_progress="hidden"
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
    apply.click(apply_pose, [token, mode, camera_source, *sliders],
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

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", share=False, show_error=True, css=PREVIEW_CSS)
