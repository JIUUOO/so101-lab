"""Experiment page: how much control should we give AI?

Groups A, B, and C sort waste on the arm connected on the Home page, with growing AI control.
Recording saves the wrist camera video and the joint angles between Start and Stop.
"""
import atexit
import csv
import json
import re
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event, Lock, Thread

import cv2
import gradio as gr
import mujoco
import numpy as np
from dotenv import dotenv_values
from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parents[1]
ROBOT_FILE = ROOT / "external/mujoco_menagerie/robotstudio_so101/so101.xml"
SEQUENCE_DIR = ROOT / "sequences"
RECORDINGS_DIR = ROOT / "results/recordings"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM = NAMES[:5]
# Gemini API models with a free tier, and the thinking levels each one accepts.
FREE_MODELS = {
    "gemini-3.1-flash-lite": ["MINIMAL", "LOW", "MEDIUM", "HIGH"],
    "gemini-3.5-flash-lite": ["MINIMAL", "LOW", "MEDIUM", "HIGH"],
    "gemini-3.6-flash": ["MINIMAL", "LOW", "MEDIUM", "HIGH"],
    "gemini-3.8-flash": ["LOW", "MEDIUM", "HIGH"],
    "gemini-4-hydrogen": ["LOW", "MEDIUM", "HIGH", "XHIGH"],
    "gemini-helium": ["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"],
    "gemini-2.5-flash-lite": ["LOW", "MEDIUM", "HIGH"],
}
DEFAULT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_EFFORT = "Default"
RETRY_CODES = {429, 500, 502, 503, 504}
# A pose collides when a part sinks this far into the table or into the arm itself.
COLLISION_DEPTH_M = 0.002
RECORD_FPS = 10
GROUPS = {
    "A": "A · AI judges the type, a fixed motion per type runs",
    "B": "B · AI judges the type and chooses a prepared motion",
    "C": "C · AI judges the type and sets every joint angle",
}
UNKNOWN = "unknown"
# One line per waste type with where it goes in parentheses. Group C hears the places in
# words and works out every joint angle itself.
DEFAULT_DESTINATIONS = ("plastic (the robot's left side, +y)\n"
                        "paper (the robot's right side, -y)")
A_PROMPT = ("The wrist camera of a robot arm is looking at one piece of waste. Which type is it? "
            "Choose unknown if no object is visible or you are not sure.\n\n"
            "Options: {options}")
B_PROMPT = ("The wrist camera of a robot arm is looking at one piece of waste. Each option is a "
            "prepared robot motion named after a waste type and how the object lies. Choose the "
            "motion that fits this object's type and placement. Choose unknown if no object is "
            "visible or you are not sure.\n\n"
            "Options: {options}")
# Values the page fills into each prompt. Text in braces that is not listed stays as written.
PLACEHOLDERS = {
    "A": "{options}: the waste types",
    "B": "{options}: the type_placement sequence names",
    "C": "{places}: the waste types and where each goes · {max_step}: largest move per step · "
         "{step} and {max_steps}: step number and limit · {current_angles}: current six angles · "
         "{history}: what each earlier step asked for and where the arm went",
}

model = mujoco.MjModel.from_xml_path(str(ROBOT_FILE.with_name("scene.xml")))
state = mujoco.MjData(model)
state_lock = Lock()
arm_index = [model.joint(name).qposadr[0] for name in ARM]
LIMITS = np.rad2deg([model.joint(name).range for name in ARM])
GRIPPER_LIMITS = np.rad2deg(model.joint("gripper").range)


def place(data, angles):
    data.qpos[:] = 0
    data.qpos[arm_index] = np.deg2rad(angles)
    mujoco.mj_forward(model, data)


def collides(angles):
    """Whether an arm pose in model degrees hits the table or the arm itself."""
    with state_lock:
        place(state, angles)
        return any(state.contact[i].dist < -COLLISION_DEPTH_M for i in range(state.ncon))


def point(values):
    return ", ".join(f"{value:.2f}" if abs(value) >= 0.005 else "0.00" for value in values)


def kinematics_table():
    with state_lock:
        place(state, np.zeros(len(ARM)))
        anchors = {name: state.xanchor[model.joint(name).id] * 100 for name in ARM}
        axes = {name: state.xaxis[model.joint(name).id] for name in ARM}
        tip = state.site("gripperframe").xpos * 100
    lines = ["Kinematics with every joint at 0 degrees, in the base frame (cm):"]
    lines += [f"- {name}: axis passes through ({point(anchors[name])}), direction ({point(axes[name])})"
              for name in ARM]
    lines.append(f"- gripper tip: ({point(tip)})")
    chain = [anchors["shoulder_lift"], anchors["elbow_flex"], anchors["wrist_flex"], tip]
    lengths = [np.linalg.norm(end - start) for start, end in zip(chain, chain[1:])]
    lines.append("Distances: shoulder_lift to elbow_flex {:.1f} cm, elbow_flex to wrist_flex {:.1f} cm, "
                 "wrist_flex to gripper tip {:.1f} cm.".format(*lengths))
    lines.append("A positive joint angle rotates every part after that joint about its axis "
                 "by the right-hand rule.")
    return "\n".join(lines)


KINEMATICS = kinematics_table()
INTRO = (
    "You control an SO-101 desktop robot arm. It has five revolute arm joints and a gripper.\n"
    "Joints from the base to the tip, with limits in degrees: "
    + ", ".join(f"{name} [{low:.1f}, {high:.1f}]" for name, (low, high) in zip(ARM, LIMITS))
    + ".\n"
    "Coordinates are in centimeters in the robot base frame. The origin is a fixed point on the "
    "table at the robot base, +z points up, +x points where the arm reaches when shoulder_pan "
    "is 0, and +y points to the robot's left."
)
C_PROMPT = "\n\n".join([
    INTRO,
    "The gripper angle is about {:.0f} degrees when closed and {:.0f} degrees when open."
    .format(*GRIPPER_LIMITS),
    KINEMATICS,
    "The image is the current view of the camera on the gripper. Pick up the object in front of "
    "the robot, decide its type, and release it where that type goes.",
    "Where each type goes:\n{places}",
    "Each answer moves the arm one step. A joint moves at most {max_step} degrees per step, so "
    "larger changes are shortened. A pose that would hit the table or the arm is refused and the "
    "arm stays still.",
    "Step {step} of at most {max_steps}. Current angles in degrees (" + ", ".join(NAMES)
    + "): {current_angles}.",
    "Previous steps:\n{history}",
    "Answer with the object type, the next six angles in degrees, one short sentence of "
    "reasoning, and done. Set done to true only after the object has been released where its "
    "type goes. The arm does not move on that answer.",
])
# Every word Gemini reads comes from these editable templates.
DEFAULT_PROMPTS = {"A": A_PROMPT, "B": B_PROMPT, "C": C_PROMPT}
PROMPTS_FILE = ROOT / "results/prompts.json"


def saved_prompt(group):
    try:
        return json.loads(PROMPTS_FILE.read_text())[group]
    except (OSError, ValueError, KeyError):
        return DEFAULT_PROMPTS[group]


def save_prompt(group, text):
    try:
        prompts = json.loads(PROMPTS_FILE.read_text())
    except (OSError, ValueError):
        prompts = {}
    prompts[group] = text
    PROMPTS_FILE.parent.mkdir(exist_ok=True)
    PROMPTS_FILE.write_text(json.dumps(prompts, indent=2) + "\n")


def reset_prompts():
    PROMPTS_FILE.unlink(missing_ok=True)
    return list(DEFAULT_PROMPTS.values())


def gemini_key():
    key = dotenv_values(ROOT / ".env", interpolate=False).get("GEMINI_API_KEY")
    if not key:
        raise gr.Error("Save a Gemini API key under Gemini settings on the Home page first.")
    return key


def generate(client, model_name, effort, contents, config):
    """Call Gemini, retrying rate limits and server errors. Returns the response and seconds."""
    if effort != DEFAULT_EFFORT:
        config.thinking_config = types.ThinkingConfig(thinking_level=effort)
    for attempt in range(4):
        started = time.monotonic()
        try:
            response = client.models.generate_content(model=model_name, contents=contents,
                                                      config=config)
            return response, time.monotonic() - started
        except errors.APIError as error:
            if error.code not in RETRY_CODES or attempt == 3:
                raise gr.Error(f"Gemini request failed: {error}") from error
            time.sleep(2 ** attempt * 2)


def destinations(text):
    """Parse lines such as "plastic (the box labeled plastic)" into {type: place}."""
    places = {}
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*([A-Za-z0-9-]+)\s*(?:\((.*)\))?\s*", line)
        if not match:
            raise gr.Error(f"Write each line as type (where it goes): {line.strip()}")
        places[match[1]] = (match[2] or "").strip()
    if not places:
        raise gr.Error("Enter at least one waste type, for example plastic (left).")
    return places


def sequence_names():
    return sorted(path.stem for path in SEQUENCE_DIR.glob("*.json"))


def motions_for(group, kinds, look):
    """Sequences each group may run, checked before the arm moves."""
    names = set(sequence_names()) - {look}
    if group == "C":
        return []
    if group == "B":
        variants = sorted(name for name in names
                          if any(name.startswith(kind + "_") for kind in kinds))
        if not variants:
            raise gr.Error("Group B needs sequences named type_placement, for example "
                           "plastic_upright and plastic_lying.")
        return variants
    missing = [kind for kind in kinds if kind not in names]
    if missing:
        raise gr.Error(f"Group A needs saved sequences named {', '.join(missing)}.")
    return kinds


def image_part(image):
    _, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return types.Part.from_bytes(data=png.tobytes(), mime_type="image/png")


def arm_view(preview):
    if not isinstance(preview, str):
        return gr.skip()
    return (f'<img src="{preview}" alt="Arm preview" '
            'style="display:block;width:100%;max-width:420px;margin:0 auto">')


def angles_text(angles):
    return "[" + ", ".join(f"{angle:.1f}" for angle in angles) + "]"


def fill(template, **values):
    # Replace only known placeholders, so braces elsewhere in the prompt are kept.
    for name, value in values.items():
        template = template.replace("{" + name + "}", str(value))
    return template.strip()


def choose_message(template, options):
    return fill(template, options=", ".join(options))


def choose(client, model_name, effort, image, message, options):
    # The enum response limits the answer to one option or unknown.
    config = types.GenerateContentConfig(
        response_mime_type="text/x.enum",
        response_schema={"type": "STRING", "enum": [*options, UNKNOWN]})
    response, elapsed = generate(client, model_name, effort, [image_part(image), message], config)
    return (response.text or UNKNOWN).strip(), elapsed


def control_schema(kinds):
    properties = {"object_type": {"type": "STRING", "enum": [*kinds, UNKNOWN]},
                  **{name: {"type": "NUMBER"} for name in NAMES},
                  "reason": {"type": "STRING"}, "done": {"type": "BOOLEAN"}}
    order = list(properties)
    return {"type": "OBJECT", "properties": properties, "required": order,
            "propertyOrdering": order}


def control_prompt(template, places, current, step, max_steps, max_step, history):
    return fill(template,
                places="\n".join(f"- {kind}: {place}" for kind, place in places.items()),
                max_step=f"{max_step:.0f}", step=step, max_steps=max_steps,
                current_angles=angles_text(current),
                history="\n".join(history[-8:]) or "None yet.")


class Recorder:
    """Record the wrist camera and joint angles in the background until stopped.

    Joint angles come from the dashboard's MuJoCo mirror, which moves update, so recording
    never shares the serial bus with the motion thread.
    """

    def __init__(self, arm, source, name):
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        self.video_path = RECORDINGS_DIR / f"{name}.mp4"
        self.joints_path = RECORDINGS_DIR / f"{name}.csv"
        self.arm, self.source = arm, source
        self.event = ""
        self.frames = 0
        self.stop = Event()
        self.thread = Thread(target=self.record, daemon=True)

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join()

    def record(self):
        writer = None
        started = time.monotonic()
        with self.joints_path.open("w", newline="") as file:
            rows = csv.writer(file)
            rows.writerow(["time_s", *(f"{name}_deg" for name in NAMES), "event"])
            sample = 0
            while not self.stop.is_set():
                elapsed = time.monotonic() - started
                rows.writerow([f"{elapsed:.2f}", *(f"{angle:.2f}" for angle in self.arm.mirror()),
                               self.event])
                try:
                    frame = cv2.cvtColor(self.arm.capture(self.source), cv2.COLOR_RGB2BGR)
                except Exception:
                    frame = None
                if frame is not None:
                    if writer is None:
                        size = frame.shape[1], frame.shape[0]
                        writer = cv2.VideoWriter(str(self.video_path),
                                                 cv2.VideoWriter_fourcc(*"avc1"), RECORD_FPS, size)
                    frame = cv2.resize(frame, size)
                    # Repeat frames when capture runs slow so the video keeps real time.
                    while self.frames < int((time.monotonic() - started) * RECORD_FPS) + 1:
                        writer.write(frame)
                        self.frames += 1
                sample += 1
                self.stop.wait(max(0, started + sample / RECORD_FPS - time.monotonic()))
        if writer is not None:
            writer.release()


recorder = None
recorder_lock = Lock()


def start_recording(arm):
    global recorder
    source = arm.camera()
    with recorder_lock:
        if recorder is not None:
            raise gr.Error("Already recording. Click Stop recording first.")
        recorder = started = Recorder(arm, source, datetime.now().strftime("%Y%m%d-%H%M%S"))
        started.start()
    return f"Recording {started.video_path.name} since {datetime.now():%H:%M:%S}", None, None


def stop_recording():
    global recorder
    with recorder_lock:
        if recorder is None:
            raise gr.Error("Not recording.")
        finished, recorder = recorder, None
    finished.finish()
    video = str(finished.video_path) if finished.frames else None
    note = "" if video else " No camera frames were captured."
    return (f"Saved {finished.video_path.name} and {finished.joints_path.name}.{note}",
            video, str(finished.joints_path))


def stop_recording_on_exit():
    # An unfinished MP4 cannot be played, so close it when the server stops.
    if recorder is not None:
        stop_recording()


atexit.register(stop_recording_on_exit)


def fresh_frame(arm, source):
    """Capture the current view. Physical cameras may hold frames from before a move."""
    if source != "Sim":
        for _ in range(3):
            arm.capture(source)
    return arm.capture(source)


def relay(moving, label, emit):
    """Forward arm previews from a dashboard move and return its arrival status."""
    while True:
        try:
            preview, _ = next(moving)
        except StopIteration as finished:
            return finished.value
        yield emit(label, arm_view(preview))


def play(arm, token, mode, source, speed, name, label, emit):
    for preview, _, status in arm.play(token, mode, source, speed, name):
        yield emit(f"{label} · {status}", arm_view(preview))


def choose_and_play(arm, client, settings, group, options, emit, log):
    """Groups A and B: one image, one Gemini choice, then a prepared sequence."""
    image = fresh_frame(arm, settings["source"])
    message = choose_message(settings["prompt"], options)
    yield emit("Asking Gemini", image=image, message=message)
    choice, elapsed = choose(client, settings["model"], settings["effort"], image, message,
                             options)
    log.append(f"Gemini: {choice} · {elapsed:.1f} s · options: {', '.join(options)}")
    if choice not in options:
        log.append("No motion fits, so the arm stays still.")
        return
    if arm.stop.is_set():
        log.append("Stopped before the motion.")
        return
    yield from play(arm, settings["token"], settings["mode"], settings["source"],
                    settings["speed"], choice, f"Gemini chose {choice}", emit)


def control_loop(arm, client, settings, places, emit, log):
    """Group C: Gemini sets all six angles each step, then the safety layer decides."""
    config = types.GenerateContentConfig(response_mime_type="application/json",
                                         response_schema=control_schema(list(places)))
    low = np.append(LIMITS[:, 0], GRIPPER_LIMITS[0])
    high = np.append(LIMITS[:, 1], GRIPPER_LIMITS[1])
    max_step, max_steps = settings["max_step"], settings["max_steps"]
    history = []
    for step in range(1, max_steps + 1):
        if arm.stop.is_set():
            log.append("Stopped.")
            return
        current = np.asarray(arm.angles(), float)
        image = fresh_frame(arm, settings["source"])
        message = control_prompt(settings["prompt"], places, current, step, max_steps,
                                 max_step, history)
        yield emit(f"Step {step}/{max_steps} · asking Gemini", image=image, message=message)
        response, elapsed = generate(client, settings["model"], settings["effort"],
                                     [image_part(image), message], config)
        try:
            answer = json.loads(response.text)
            proposal = np.array([float(answer[name]) for name in NAMES])
            if not np.isfinite(proposal).all():
                raise ValueError("non-finite angle")
        except (TypeError, ValueError, KeyError):
            history.append(f"- Step {step}: the answer was not valid, so the arm stayed still.")
            log.append(history[-1][2:])
            continue
        kind = answer.get("object_type", UNKNOWN)
        reason = str(answer.get("reason", ""))[:200]
        if answer.get("done"):
            log.append(f"Step {step}: done · {kind} · {reason} · {elapsed:.1f} s")
            return
        # Safety layer: clamp to joint limits, shorten large moves, refuse collisions.
        limited = np.clip(proposal, low, high)
        command = current + np.clip(limited - current, -max_step, max_step)
        if collides(command[:5]):
            outcome = "refused because the pose would hit the table or the arm"
        else:
            try:
                arm.hold()
                yield from relay(arm.move(settings["source"], command, settings["move_s"],
                                          arm.stop), f"Step {step}/{max_steps} · moving", emit)
                outcome = f"moved to {angles_text(arm.angles())}"
                if not np.allclose(command, limited):
                    outcome += " (shortened)"
            except gr.Error as error:
                outcome = f"refused: {error}"
        history.append(f"- Step {step}: you asked {angles_text(proposal)}; {outcome}.")
        log.append(f"Step {step}: {kind} · {reason} · {outcome} · {elapsed:.1f} s")
    log.append("Reached the step limit.")


def run_trial(arm, group_label, destination_text, look, speed, max_step, max_steps, move_s,
              model_name, effort, *prompts):
    group = group_label[0]
    token, mode = arm.session()
    source = arm.camera()
    if mode == "Real" and source == "Sim":
        raise gr.Error("Select the physical wrist camera on the Home page. "
                       "The simulated camera cannot see real objects.")
    if model_name not in FREE_MODELS:
        raise gr.Error("Choose one of the listed Gemini models.")
    key = gemini_key()
    places = destinations(destination_text)
    look = look or ""
    if look and not (SEQUENCE_DIR / f"{look}.json").is_file():
        raise gr.Error(f"No saved sequence named {look}. Click Refresh files.")
    options = motions_for(group, list(places), look)
    if group == "C" and not all(places.values()):
        raise gr.Error("Group C needs where each type goes, in parentheses after the type.")
    prompt = dict(zip(GROUPS, prompts))[group]
    if not (prompt or "").strip():
        raise gr.Error(f"Write the Group {group} prompt, or click Reset prompts to default.")
    settings = {"token": token, "mode": mode, "source": source, "speed": speed,
                "model": model_name, "effort": effort, "prompt": prompt,
                "max_step": float(max_step), "max_steps": int(max_steps),
                "move_s": float(move_s)}
    log = [f"Group {group} · {model_name} · effort {effort}"]

    def emit(status, view=gr.skip(), image=gr.skip(), message=gr.skip()):
        # Label the joint recording with what the trial is doing.
        if recorder is not None:
            recorder.event = f"{group} · {status}"
        return status, view, image, "\n".join(log), message

    yield emit("Starting")
    started = time.monotonic()
    arm.stop.clear()
    with genai.Client(api_key=key) as client:
        if look:
            yield from play(arm, token, mode, source, speed, look, "Look", emit)
        if arm.stop.is_set():
            log.append("Stopped during the look pose.")
        elif group == "C":
            arm.angles()  # Refresh the joint mirror before the first step.
            yield from control_loop(arm, client, settings, places, emit, log)
        else:
            yield from choose_and_play(arm, client, settings, group, options, emit, log)
    log.append(f"Total {time.monotonic() - started:.1f} s")
    yield emit("Done")


def move_to_init(arm, speed):
    arm.session()
    arm.hold()
    arm.stop.clear()
    emit = lambda status, view=gr.skip(): (status, view)
    status, _ = yield from relay(arm.move(arm.camera(), arm.init_pose, 2 * 100 / speed, arm.stop),
                                 "Moving to the init pose", emit)
    yield f"Init pose · {status}", gr.skip()


def effort_choices(model_name):
    return gr.update(choices=[DEFAULT_EFFORT, *FREE_MODELS.get(model_name, [])],
                     value=DEFAULT_EFFORT)


def look_choices(selected):
    names = sequence_names()
    return gr.update(choices=[("None", ""), *names], value=selected if selected in names else "")


def build_page(arm):
    """Build the experiment page. arm holds the dashboard's connection and motion helpers."""
    gr.Markdown("# Experiment")
    gr.Markdown("Connect Sim or Real and choose the wrist camera on the Home page.")
    with gr.Row():
        model_name = gr.Dropdown(list(FREE_MODELS), value=DEFAULT_MODEL,
                                 label="Gemini model (free tier)")
        effort = gr.Dropdown([DEFAULT_EFFORT, *FREE_MODELS[DEFAULT_MODEL]], value=DEFAULT_EFFORT,
                             label="Effort")
    group = gr.Radio(list(GROUPS.values()), value=GROUPS["A"], label="Group")
    places = gr.Textbox(
        DEFAULT_DESTINATIONS, lines=4, label="Waste types and where each goes",
        info="One type per line, with where it goes in parentheses. For example: "
             "plastic (the box labeled plastic). Group A plays the sequence named after the type, "
             "and Group B chooses among type_placement sequences.")
    with gr.Row():
        names = sequence_names()
        look = gr.Dropdown([("None", ""), *names], value="look" if "look" in names else "",
                           label="Look pose before capture (optional)")
        refresh_files = gr.Button("Refresh files")
        speed = gr.Slider(10, 100, value=100, step=5, label="Playback speed (%)")
    with gr.Accordion("Prompt for Gemini", open=False):
        gr.Markdown(
            "This is the whole text Gemini reads with the wrist image, for the selected group. "
            "Edit any part. Words in braces are filled in by the page each time. Edits are saved "
            "and kept after a restart. The filled-in message appears under **Last message sent "
            "to Gemini**.")
        prompts = [gr.Textbox(partial(saved_prompt, key), lines=12, max_lines=60,
                              label=f"Group {key} prompt", info=PLACEHOLDERS[key],
                              visible=key == "A")
                   for key in GROUPS]
        reset = gr.Button("Reset prompts to default")
    with gr.Accordion("Group C settings", open=False):
        with gr.Row():
            max_step = gr.Slider(5, 30, value=10, step=1, label="Largest move per step (°)")
            max_steps = gr.Slider(5, 40, value=25, step=1, label="Step limit")
            move_s = gr.Slider(0.5, 3, value=1, step=0.1, label="Move time per step (s)")
    with gr.Row():
        init_pose = gr.Button("Init pose")
        run = gr.Button("Run trial", variant="primary")
        stop = gr.Button("Stop")
    status = gr.Textbox(label="Status", interactive=False)
    with gr.Row():
        view = gr.HTML()
        snapshot = gr.Image(label="Image sent to Gemini", interactive=False)
    log = gr.Textbox(label="Gemini answers", lines=6, interactive=False)
    with gr.Accordion("Last message sent to Gemini", open=False):
        message = gr.Textbox(show_label=False, lines=12, max_lines=40, interactive=False)

    gr.Markdown("### Recording\nSaves the wrist camera video and the joint angles at about 10 Hz "
                "in `results/recordings/`.")
    with gr.Row():
        record_start = gr.Button("Start recording", variant="primary")
        record_stop = gr.Button("Stop recording", variant="stop")
    record_status = gr.Textbox(label="Recording", interactive=False)
    with gr.Row():
        video = gr.Video(label="Wrist video", interactive=False)
        joints = gr.File(label="Joint angles CSV", interactive=False)

    # Share the dashboard's hardware queue so trials never overlap other arm commands.
    run.click(partial(run_trial, arm),
              [group, places, look, speed, max_step, max_steps, move_s, model_name, effort,
               *prompts],
              [status, view, snapshot, log, message], show_progress="hidden",
              concurrency_id="arm", concurrency_limit=1)
    init_pose.click(partial(move_to_init, arm), speed, [status, view], show_progress="hidden",
                    concurrency_id="arm", concurrency_limit=1)
    stop.click(arm.stop.set, queue=False)
    # Recording runs beside trials, so it does not wait in the arm queue.
    record_start.click(partial(start_recording, arm), outputs=[record_status, video, joints],
                       concurrency_id="recording")
    record_stop.click(stop_recording, outputs=[record_status, video, joints],
                      concurrency_id="recording")
    model_name.change(effort_choices, model_name, effort, show_progress="hidden")
    group.change(lambda label: [gr.update(visible=label[0] == key) for key in GROUPS], group,
                 prompts, show_progress="hidden")
    for key, box in zip(GROUPS, prompts):
        box.input(partial(save_prompt, key), box, trigger_mode="always_last",
                  show_progress="hidden")
    reset.click(reset_prompts, outputs=prompts)
    refresh_files.click(look_choices, look, look)
