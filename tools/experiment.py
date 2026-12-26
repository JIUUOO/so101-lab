"""Experiment page: how accurately an LLM places the SO-101 gripper with joint angles alone.

Gemini receives a target point for the gripper tip and answers with five joint angles.
MuJoCo forward kinematics scores each answer, so the arm never moves.
"""
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from threading import Event, Lock

import gradio as gr
import mujoco
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parents[1]
ROBOT_FILE = ROOT / "external/mujoco_menagerie/robotstudio_so101/so101.xml"
SEQUENCE_DIR = ROOT / "sequences"
RESULTS_DIR = ROOT / "results"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM = NAMES[:5]
DEFAULT_MODEL = "gemini-3.1-flash-lite"
THINKING_LEVELS = ["Model default", "MINIMAL", "LOW", "MEDIUM", "HIGH"]
# Each condition sets the robot knowledge in the first message and whether Gemini
# hears where its answer landed and may correct it.
CONDITIONS = {
    "1 · Joint names only": ("names", False),
    "2 · Raw robot file": ("file", False),
    "3 · Kinematics table": ("table", False),
    "4 · Kinematics table + feedback": ("table", True),
}
TARGET_SOURCES = ["Random reachable", "Taught poses"]
# A pose collides when a part sinks this far into the table or into the arm itself.
COLLISION_DEPTH_M = 0.002
# Random targets stay above the table, in front of the base, and away from the base.
TARGET_MIN_HEIGHT_CM = 2.0
TARGET_MIN_REACH_CM = 10.0
TARGET_PAN_DEG = 90.0
RETRY_CODES = {429, 500, 502, 503, 504}
FIELDS = ["run", "time", "model", "thinking", "condition", "target", "repeat", "round",
          "target_x", "target_y", "target_z", *ARM, "clamped", "reached_x", "reached_y",
          "reached_z", "error_cm", "collision", "response_s", "thought_tokens", "invalid"]
SUMMARY_COLUMNS = ["Condition", "Trials", "Invalid", "Mean error (cm)", "Median error (cm)",
                   "Within 2 cm (%)", "Within 5 cm (%)", "Collisions (%)", "Clamped (%)",
                   "Time per trial (s)", "Thinking tokens per answer"]
ROUND_COLUMNS = ["Round", "Answers", "Mean error (cm)", "Median error (cm)", "Within 2 cm (%)"]
ANSWER_COLUMNS = ["condition", "target", "repeat", "round", "error_cm", "clamped", "collision",
                  "response_s", "invalid"]
ANSWER_SCHEMA = {"type": "OBJECT", "properties": {name: {"type": "NUMBER"} for name in ARM},
                 "required": list(ARM), "propertyOrdering": list(ARM)}

model = mujoco.MjModel.from_xml_path(str(ROBOT_FILE.with_name("scene.xml")))
state = mujoco.MjData(model)
reference_state = mujoco.MjData(model)
state_lock = Lock()
arm_index = [model.joint(name).qposadr[0] for name in ARM]
LIMITS = np.rad2deg([model.joint(name).range for name in ARM])
ghost_options = mujoco.MjvOption()
ghost_options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
ghost_perturb = mujoco.MjvPerturb()
# A wide three-quarter view keeps targets anywhere in the workspace in frame.
view = mujoco.MjvCamera()
view.type = mujoco.mjtCamera.mjCAMERA_FREE
view.lookat[:] = (0.15, 0.0, 0.17)
view.azimuth, view.elevation, view.distance = 205, -22, 1.05
stop_run = Event()


def place(data, angles):
    data.qpos[:] = 0
    data.qpos[arm_index] = np.deg2rad(angles)
    mujoco.mj_forward(model, data)


def forward(angles):
    """Return the gripper tip in cm and whether the pose hits the table or the arm itself."""
    with state_lock:
        place(state, angles)
        tip = state.site("gripperframe").xpos * 100
        collision = any(state.contact[i].dist < -COLLISION_DEPTH_M for i in range(state.ncon))
    return tip, collision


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
with state_lock:
    place(state, np.zeros(len(ARM)))
    PAN_AXIS_CM = state.xanchor[model.joint("shoulder_pan").id] * 100
INTRO = (
    "You control an SO-101 desktop robot arm in a simulation. It has five revolute arm joints "
    "and a gripper.\n"
    "Joints from the base to the tip, with limits in degrees: "
    + ", ".join(f"{name} [{low:.1f}, {high:.1f}]" for name, (low, high) in zip(ARM, LIMITS))
    + ".\n"
    "Coordinates are in centimeters in the robot base frame. The origin is a fixed point on the "
    "table at the robot base, +z points up, +x points where the arm reaches when shoulder_pan "
    "is 0, and +y points to the robot's left."
)
FILE_NOTE = ("The robot model file below is MuJoCo MJCF. Its lengths are in meters and its joint "
             "ranges in radians. Its world frame is the base frame above. The gripper tip is the "
             "site named gripperframe.")


def first_message(info, target):
    x, y, z = target
    parts = [INTRO]
    if info == "file":
        parts += [FILE_NOTE, ROBOT_FILE.read_text()]
    elif info == "table":
        parts.append(KINEMATICS)
    parts.append(f"Choose joint angles that put the gripper tip, the point between the jaws, at "
                 f"x={x:.1f}, y={y:.1f}, z={z:.1f} cm. Answer with the five joint angles in degrees.")
    return "\n\n".join(parts)


def feedback_message(tip, error, clamped, collision):
    x, y, z = tip
    text = f"With those angles the gripper tip reached x={x:.1f}, y={y:.1f}, z={z:.1f} cm, " \
           f"{error:.1f} cm from the target."
    if clamped:
        text += f" {', '.join(clamped)} exceeded the joint limits and were clamped."
    if collision:
        text += " The arm would hit the table or itself."
    return text + " Answer with corrected joint angles."


def alignment(calibration_id):
    """Sign and offset that turn saved encoder angles into model angles, as in the dashboard."""
    identity = np.ones(len(ARM)), np.zeros(len(ARM))
    calibration = ROOT / "calibration" / f"{calibration_id}.json"
    if not calibration_id or not calibration.is_file():
        return identity
    values = json.loads(calibration.read_text())
    key = json.dumps([calibration_id, [(name, values[name]) for name in NAMES]], sort_keys=True)
    profile = ROOT / "alignments" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    if not profile.is_file():
        return identity
    saved = json.loads(profile.read_text())
    return np.asarray(saved["sign"], float)[:5], np.asarray(saved["offset"], float)[:5]


def random_targets(count, seed):
    rng = np.random.default_rng(seed)
    low, high = LIMITS[:4].T.copy()
    low[0], high[0] = -TARGET_PAN_DEG, TARGET_PAN_DEG
    pan_axis = PAN_AXIS_CM
    targets = []
    for _ in range(10000):
        if len(targets) == count:
            return targets
        angles = np.append(rng.uniform(low, high), 0.0)
        tip, collision = forward(angles)
        if collision or tip[2] < TARGET_MIN_HEIGHT_CM or tip[0] < pan_axis[0] \
                or np.hypot(*(tip[:2] - pan_axis[:2])) < TARGET_MIN_REACH_CM:
            continue
        targets.append({"id": f"random-{seed}-{len(targets) + 1}", "angles": angles,
                        "tip": tip.round(1)})
    raise gr.Error("Could not sample enough reachable targets.")


def taught_targets():
    targets = []
    for path in sorted(SEQUENCE_DIR.glob("*.json")):
        document = json.loads(path.read_text())
        sign, offset = alignment(document.get("calibration_id"))
        for name, pose in document.get("poses", {}).items():
            angles = sign * np.asarray(pose[:5], float) + offset
            tip = forward(angles)[0].round(1)
            # Skip poses below the model table and near-duplicates such as a shared start pose.
            if tip[2] < 1 or any(np.linalg.norm(tip - target["tip"]) < 1 for target in targets):
                continue
            targets.append({"id": f"{path.stem}:{name}", "angles": angles, "tip": tip})
    if not targets:
        raise gr.Error("No saved sequence poses found in sequences/.")
    return targets


def make_targets(source, count, seed):
    return taught_targets() if source == "Taught poses" else random_targets(int(count), int(seed))


def ask(client, model_name, thinking, contents):
    config = types.GenerateContentConfig(response_mime_type="application/json",
                                         response_schema=ANSWER_SCHEMA)
    if thinking != "Model default":
        config.thinking_config = types.ThinkingConfig(thinking_level=thinking)
    for attempt in range(4):
        started = time.monotonic()
        try:
            response = client.models.generate_content(model=model_name, contents=contents,
                                                      config=config)
            break
        except errors.APIError as error:
            if error.code not in RETRY_CODES or attempt == 3:
                raise gr.Error(f"Gemini request failed: {error}") from error
            time.sleep(2 ** attempt * 2)
    elapsed = time.monotonic() - started
    usage = response.usage_metadata
    thoughts = (usage.thoughts_token_count or 0) if usage else 0
    reply = response.candidates[0].content if response.candidates else None
    return response.text, reply, elapsed, thoughts


def parse_angles(text):
    answer = json.loads(text)
    angles = np.array([float(answer[name]) for name in ARM])
    if not np.isfinite(angles).all():
        raise ValueError("non-finite angle")
    return angles


def run_trial(client, settings, condition, target, repeat, rounds):
    """Yield one result row per answer. Only the feedback condition answers more than once."""
    info, feedback = CONDITIONS[condition]
    contents = [types.Content(role="user", parts=[types.Part.from_text(
        text=first_message(info, target["tip"]))])]
    for round_number in range(1, (rounds if feedback else 1) + 1):
        text, reply, elapsed, thoughts = ask(client, settings["model"], settings["thinking"], contents)
        row = {**settings, "time": datetime.now().isoformat(timespec="seconds"),
               "condition": condition, "target": target["id"], "repeat": repeat,
               "round": round_number, "response_s": round(elapsed, 2), "thought_tokens": thoughts,
               **dict(zip(("target_x", "target_y", "target_z"), target["tip"].tolist())),
               "collision": False, "clamped": "", "invalid": ""}
        try:
            angles = parse_angles(text)
        except (TypeError, ValueError, KeyError) as error:
            # An unusable answer ends the trial and counts as a miss.
            yield {**row, "invalid": f"{type(error).__name__}: {error}"[:200]}, None
            return
        clamped = [name for name, angle, (low, high) in zip(ARM, angles, LIMITS)
                   if not low <= angle <= high]
        safe = np.clip(angles, LIMITS[:, 0], LIMITS[:, 1])
        tip, collision = forward(safe)
        error = float(np.linalg.norm(tip - target["tip"]))
        yield {**row, **dict(zip(ARM, angles.round(2).tolist())), "clamped": " ".join(clamped),
               **dict(zip(("reached_x", "reached_y", "reached_z"), tip.round(2).tolist())),
               "error_cm": round(error, 2), "collision": collision}, safe
        if reply is None:
            return
        contents += [reply, types.Content(role="user", parts=[types.Part.from_text(
            text=feedback_message(tip, error, clamped, collision))])]


def render_answer(angles, target):
    """Draw Gemini's pose, a transparent valid pose, and a red target sphere."""
    with state_lock:
        place(state, angles)
        place(reference_state, target["angles"])
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            renderer.update_scene(state, camera=view)
            scene = renderer.scene
            first_ghost = scene.ngeom
            mujoco.mjv_addGeoms(model, reference_state, ghost_options, ghost_perturb,
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
            for index in range(first_ghost, scene.ngeom):
                scene.geoms[index].rgba[:] = (0.4, 0.65, 1.0, 0.3)
                scene.geoms[index].transparent = 1
            if scene.ngeom < scene.maxgeom:
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([0.012, 0, 0]), target["tip"] / 100,
                                    np.eye(3).ravel(), np.array([1, 0.2, 0.2, 1], np.float32))
                scene.ngeom += 1
            return renderer.render().copy()


def percent(mask):
    return round(100 * float(mask.mean())) if len(mask) else 0


# Invalid answers have no error, so a group can be empty.
def mean(values):
    return round(float(values.mean()), 1) if values.notna().any() else None


def median(values):
    return round(float(values.median()), 1) if values.notna().any() else None


def summarize(rows):
    if not rows:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    frame = pd.DataFrame(rows, columns=FIELDS)
    trial = ["condition", "target", "repeat"]
    final = frame.sort_values("round").groupby(trial, sort=False).tail(1)
    per_trial_time = frame.groupby(trial, sort=False)["response_s"].sum()
    table = []
    for condition, group in final.groupby("condition", sort=False):
        error = pd.to_numeric(group["error_cm"], errors="coerce")
        table.append({
            "Condition": condition,
            "Trials": len(group),
            "Invalid": int((group["invalid"] != "").sum()),
            "Mean error (cm)": mean(error),
            "Median error (cm)": median(error),
            "Within 2 cm (%)": percent(error < 2),
            "Within 5 cm (%)": percent(error < 5),
            "Collisions (%)": percent(group["collision"].astype(bool)),
            "Clamped (%)": percent(group["clamped"] != ""),
            "Time per trial (s)": round(per_trial_time.loc[condition].mean(), 1),
            "Thinking tokens per answer": round(
                frame.loc[frame["condition"] == condition, "thought_tokens"].mean()),
        })
    return pd.DataFrame(table, columns=SUMMARY_COLUMNS)


def error_by_round(rows):
    if not rows:
        return pd.DataFrame(columns=ROUND_COLUMNS)
    frame = pd.DataFrame(rows, columns=FIELDS)
    frame = frame[frame["condition"].map(lambda condition: CONDITIONS[condition][1])]
    table = []
    for round_number, group in frame.groupby("round"):
        error = pd.to_numeric(group["error_cm"], errors="coerce")
        table.append({"Round": round_number, "Answers": len(group),
                      "Mean error (cm)": mean(error),
                      "Median error (cm)": median(error),
                      "Within 2 cm (%)": percent(error < 2)})
    return pd.DataFrame(table, columns=ROUND_COLUMNS)


def latest_answers(rows, limit=30):
    return pd.DataFrame(rows[::-1][:limit], columns=ANSWER_COLUMNS)


def run_experiment(model_name, thinking, conditions, source, count, seed, repeats, rounds):
    key = dotenv_values(ROOT / ".env", interpolate=False).get("GEMINI_API_KEY")
    if not key:
        raise gr.Error("Save a Gemini API key on the dashboard page first.")
    if not conditions:
        raise gr.Error("Select at least one condition.")
    model_name = (model_name or "").strip() or DEFAULT_MODEL
    targets = make_targets(source, count, seed)
    repeats, rounds = int(repeats), int(rounds)
    order = [condition for condition in CONDITIONS if condition in conditions]
    total = len(targets) * len(order) * repeats
    stop_run.clear()
    RESULTS_DIR.mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"exp1-{run_id}.csv"
    settings = {"run": run_id, "model": model_name, "thinking": thinking}
    rows = []
    done = 0
    with genai.Client(api_key=key) as client, path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        # Interleave conditions per target so a stopped run still compares them fairly.
        for repeat in range(1, repeats + 1):
            for target in targets:
                for condition in order:
                    if stop_run.is_set():
                        yield (f"Stopped after {done} of {total} trials. Saved {path.name}.",
                               gr.skip(), summarize(rows), error_by_round(rows),
                               latest_answers(rows), str(path))
                        return
                    for row, angles in run_trial(client, settings, condition, target, repeat, rounds):
                        rows.append(row)
                        writer.writerow(row)
                        file.flush()
                        result = row["invalid"] or f"error {row['error_cm']:.1f} cm"
                        status = (f"Trial {done + 1}/{total} · {condition} · {target['id']} · "
                                  f"round {row['round']} · {result}")
                        image = render_answer(angles, target) if angles is not None else gr.skip()
                        yield (status, image, summarize(rows), error_by_round(rows),
                               latest_answers(rows), str(path))
                    done += 1
    yield (f"Finished {total} trials. Saved {path.name}.", gr.skip(), summarize(rows),
           error_by_round(rows), latest_answers(rows), str(path))


def show_prompt(condition, source, count, seed):
    try:
        target = make_targets(source, count, seed)[0]
    except gr.Error as error:
        return str(error)
    return first_message(CONDITIONS[condition][0], target["tip"])


def list_models(current):
    key = dotenv_values(ROOT / ".env", interpolate=False).get("GEMINI_API_KEY")
    if not key:
        raise gr.Error("Save a Gemini API key on the dashboard page first.")
    with genai.Client(api_key=key) as client:
        names = sorted(item.name.removeprefix("models/") for item in client.models.list()
                       if "generateContent" in (item.supported_actions or [])
                       and "gemini" in item.name and "image" not in item.name)
    return gr.update(choices=names, value=current)


def build_page():
    gr.Markdown("# Experiment 1 · Joint control by an LLM")
    gr.Markdown(
        "Gemini gets a target point for the gripper tip and answers with five joint angles. "
        "MuJoCo computes where the tip would land, so the arm does not move. Each condition gives "
        "Gemini different robot knowledge. Code execution is off, so Gemini must work out the "
        "angles itself. Every answer is saved as CSV in `results/`.")
    with gr.Row():
        model_name = gr.Dropdown([DEFAULT_MODEL], value=DEFAULT_MODEL, allow_custom_value=True,
                                 label="Gemini model")
        refresh_models = gr.Button("Refresh models")
        thinking = gr.Dropdown(THINKING_LEVELS, value="Model default", label="Thinking level")
    conditions = gr.CheckboxGroup(list(CONDITIONS), value=list(CONDITIONS), label="Conditions")
    with gr.Row():
        source = gr.Radio(TARGET_SOURCES, value=TARGET_SOURCES[0], label="Targets")
        count = gr.Number(10, minimum=1, maximum=100, precision=0, label="Random targets")
        seed = gr.Number(0, precision=0, label="Random seed")
        repeats = gr.Number(1, minimum=1, maximum=10, precision=0, label="Repeats per target")
        rounds = gr.Slider(2, 10, value=5, step=1, label="Feedback rounds (condition 4)")
    with gr.Row():
        run = gr.Button("Run experiment", variant="primary")
        stop = gr.Button("Stop")
    status = gr.Textbox(label="Status", interactive=False)
    with gr.Row():
        image = gr.Image(label="Latest answer · red: target · blue: one valid pose",
                         interactive=False)
        with gr.Column():
            summary = gr.Dataframe(summarize([]), interactive=False,
                                   label="Summary by condition · final answer of each trial")
            by_round = gr.Dataframe(error_by_round([]), interactive=False,
                                    label="Feedback condition · error by round")
    answers = gr.Dataframe(latest_answers([]), interactive=False, label="Latest answers")
    results_file = gr.File(label="Results CSV", interactive=False)
    with gr.Accordion("First message sent to Gemini", open=False):
        prompt_condition = gr.Dropdown(list(CONDITIONS), value=list(CONDITIONS)[0],
                                       label="Condition")
        prompt_view = gr.Textbox(show_prompt(list(CONDITIONS)[0], TARGET_SOURCES[0], 10, 0),
                                 lines=12, max_lines=40, interactive=False,
                                 label="Message for the first target")

    queue = dict(concurrency_id="experiment", concurrency_limit=1)
    run.click(run_experiment,
              [model_name, thinking, conditions, source, count, seed, repeats, rounds],
              [status, image, summary, by_round, answers, results_file],
              show_progress="hidden", **queue)
    stop.click(stop_run.set, queue=False)
    refresh_models.click(list_models, model_name, model_name)
    gr.on([prompt_condition.change, source.change, count.change, seed.change], show_prompt,
          [prompt_condition, source, count, seed], prompt_view, show_progress="hidden")
