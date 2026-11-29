"""Local, single-operator SO-101 dashboard. Run with uv run python tools/dashboard.py."""
import atexit
import base64
from io import BytesIO
import time
from pathlib import Path
from uuid import uuid4

import cv2
import gradio as gr
import mujoco
import numpy as np

from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "external/mujoco_menagerie/robotstudio_so101/scene.xml"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
PREVIEW_WIDTH = 840
PREVIEW_HEIGHT = 630
model = mujoco.MjModel.from_xml_path(str(SCENE))
model.vis.global_.offwidth = max(model.vis.global_.offwidth, PREVIEW_WIDTH)
model.vis.global_.offheight = max(model.vis.global_.offheight, PREVIEW_HEIGHT)
data = mujoco.MjData(model)
indices = [model.joint(name).qposadr[0] for name in NAMES]
limits = np.rad2deg([model.joint(name).range for name in NAMES])
slider_limits = np.column_stack((np.ceil(limits[:, 0] * 10),
                                 np.floor(limits[:, 1] * 10))) / 10
robot = None
connection = None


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


def render(camera=-1, trail=(), width=320, height=240):
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        renderer.update_scene(data, camera=camera)
        scene = renderer.scene
        for start, end in zip(trail, trail[1:]):
            if np.linalg.norm(end - start) < 1e-6:
                continue
            line = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                line, mujoco.mjtGeom.mjGEOM_LINE,
                np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                np.array([0.0, 0.85, 1.0, 1.0], dtype=np.float32),
            )
            mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 3, start, end)
            scene.ngeom += 1
        return renderer.render().copy()


def preview_image(trail=()):
    image = render(trail=trail, width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def connect(mode, port, robot_id):
    global robot, connection
    disconnect()
    if mode == "Real":
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot = SO101Follower(SO101FollowerConfig(
            port=port, id=robot_id, use_degrees=True, max_relative_target=3.0))
        try:
            robot.connect(calibrate=False)
            if not robot.is_calibrated:
                raise gr.Error("Calibrate this arm with LeRobot first.")
            angles = measured_pose()
        except Exception:
            disconnect()
            raise
    else:
        angles = np.rad2deg(data.qpos[indices])
    preview = preview_image() if mode == "Sim" else ""
    angles = np.clip(np.round(angles, 1), *slider_limits.T)
    connection = uuid4().hex
    return connection, mode, *angles.tolist(), preview, None, ""


def check_connection(token, mode):
    # The selected target can change before its disconnect event runs.
    connected_mode = "Real" if robot is not None else "Sim"
    if not token or token != connection or mode != connected_mode:
        raise gr.Error("This session is disconnected. Click Connect / switch, then retry.")


def apply_pose(token, mode, *angles):
    check_connection(token, mode)
    angles = np.asarray(angles, dtype=float)
    if not np.all((angles >= slider_limits[:, 0]) & (angles <= slider_limits[:, 1])):
        raise gr.Error("Set all six angles within the slider limits.")
    if robot is None:
        initial = data.qpos[indices].copy()
        displacement = np.deg2rad(angles) - initial
        trail = [data.site("gripperframe").xpos.copy()]

        # Ease in and out, starting from the last displayed pose.
        started = time.monotonic()
        for frame, progress in enumerate(np.linspace(0, 1, 25)[1:], start=1):
            # Count rendering and delivery time toward the playback interval.
            remaining = started + frame / 12 - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            blend = 3 * progress**2 - 2 * progress**3
            data.qpos[indices] = initial + displacement * blend
            mujoco.mj_forward(model, data)
            trail.append(data.site("gripperframe").xpos.copy())

            # Gradio may resume the generator on a different thread.
            # Render and close the OpenGL context before yielding each frame.
            yield preview_image(trail)
        return

    target = angles.copy()
    target[-1] = np.interp(target[-1], limits[-1], [0, 100])
    action = dict(zip((name + ".pos" for name in NAMES), target.tolist()))
    # Each write is clipped relative to the measured pose. Re-read between writes.
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        robot.send_action(action)
        time.sleep(1 / 30)
        if np.max(np.abs(measured_pose() - angles)) < 3:
            yield ""
            return
    raise gr.Error("The arm did not reach the requested pose.")


def capture(token, mode, index):
    check_connection(token, mode)
    if robot is None:
        return render("wrist_cam")
    camera = cv2.VideoCapture(int(index))
    try:
        ok, image = camera.read()
        if not ok:
            raise gr.Error("Could not read the wrist camera.")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    finally:
        camera.release()


def analyze(image, prompt):
    if image is None:
        raise gr.Error("Capture a wrist image first.")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    photo = types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")
    with genai.Client() as client:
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
    token = gr.State()
    with gr.Row():
        mode = gr.Radio(["Sim", "Real"], value="Sim", label="Target")
        status = gr.Textbox(label="Connected to", value="Disconnected", interactive=False)
    with gr.Accordion("Real hardware", open=False):
        port = gr.Textbox(label="Serial port")
        robot_id = gr.Textbox(label="Calibration ID", value="my_so101")
        camera_id = gr.Number(label="Wrist camera index", value=0, precision=0)
    with gr.Row():
        start = gr.Button("Connect / switch")
        stop = gr.Button("Disconnect")
    with gr.Row():
        with gr.Column():
            sliders = []
            for name, (low, high) in zip(NAMES, slider_limits):
                sliders.append(gr.Slider(float(low), float(high), step=0.1,
                                         value=0, label=name + " (°)"))
            apply = gr.Button("Apply pose")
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
    wrist = gr.Image(label="Wrist snapshot", type="pil", interactive=False)
    snap = gr.Button("Capture wrist image")
    prompt = gr.Textbox(label="Prompt", value="Describe what the wrist camera sees.")
    run = gr.Button("Send snapshot and prompt to Gemini")
    result = gr.Textbox(label="Result", interactive=False)

    # Serialize hardware events and reject commands left over from an old connection.
    queue = dict(concurrency_id="arm", concurrency_limit=1)
    outputs = [token, status, *sliders, preview, wrist, result]
    start.click(connect, [mode, port, robot_id], outputs, **queue)
    def clear_connection():
        disconnect()
        return None, "Disconnected", *([0] * 6), "", None, ""

    stop.click(clear_connection, outputs=outputs, **queue)
    mode.input(clear_connection, outputs=outputs, **queue)
    apply.click(apply_pose, [token, mode, *sliders], preview, show_progress="hidden", **queue)
    snap.click(capture, [token, mode, camera_id], wrist, **queue)
    run.click(analyze, [wrist, prompt], result)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", share=False, show_error=True, css=PREVIEW_CSS)
