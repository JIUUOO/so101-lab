# SO-101 Lab

## Setup (macOS)

1. Install uv.

   ```bash
   brew install uv
   ```

2. Clone the repository and open it.

   ```bash
   git clone https://github.com/JIUUOO/so101-lab.git
   cd so101-lab
   ```

3. Download the MuJoCo model.

   ```bash
   git submodule update --init
   ```

4. Install the project dependencies.

   ```bash
   uv sync --locked
   ```

5. Activate the virtual environment.

   ```bash
   source .venv/bin/activate
   ```

6. Start the dashboard.

   ```bash
   python tools/dashboard.py
   ```

   You can also start it with `uv run python tools/dashboard.py` without activating the environment. Run `deactivate` to leave an activated environment.

## Usage

1. Open the localhost URL printed in the terminal.
2. Select **Sim** or **Real**, then click **Connect / switch**. For **Real**, choose a serial port and enter the LeRobot calibration ID first. The default ID, `oscar`, loads `calibration/oscar.json` from this repository. Use **Refresh ports** after plugging in the arm.
3. Adjust the six joint sliders and click **Apply pose**. The preview shows the current arm, a translucent blue target, the gray planned path, and the cyan traveled path. In **Real**, the solid arm follows measured joints. The preview assumes the calibrated joint directions and zeros match the MuJoCo model.
4. Select a camera in **Wrist camera**. The simulated view updates with each simulated move. A physical camera streams continuously. Click **Capture wrist image** to freeze a separate snapshot for Gemini. Use **Refresh cameras** after plugging one in. You can use a physical camera while running Sim or before connecting the arm.
5. To analyze the snapshot, save your API key under **Gemini settings**, edit the prompt, then click **Send snapshot and prompt to Gemini**. The response appears under **Result**.
6. Click **Disconnect** when finished. Disconnecting the real arm releases motor torque.

Target, serial port, calibration ID, camera, joint angles, and prompt are saved in `.env` when edited and restored when the page opens. Use **Restore saved angles** to recall your target after connecting to a real arm, which initially shows its measured angles.

## AI sorting

1. Teach one sequence per object and save it under a name that describes the object or bin, for example `plastic` and `paper`. Each sequence should pick the object up, drop it in its bin, and return. Optionally save a `look` sequence that points the wrist camera at the object.
2. Open **AI sorting**. Choose the look pose if you have one. Every other saved sequence is an option.
3. Click **Classify only** to check Gemini's answer without moving, or **Classify and sort** to play the chosen sequence. The image sent to Gemini, the answer, the response time, and the options appear below.

Gemini chooses by file name and can only answer a saved sequence name or `unknown`. An `unknown` answer leaves the arm still, so keep unrelated test sequences out of `sequences/` or give them names that match no object. **Playback speed (%)** under **Teach and replay** also applies here. Sorting needs a saved Gemini API key.

## Experiment page

Click **Experiment** in the top bar, or open `/experiment`. Each group gives Gemini more control over the same sorting task.

- **A**: Gemini judges the waste type, then the sequence with that name plays, such as `plastic` or `paper`.
- **B**: Gemini judges the type and chooses among sequences named `<type>_<placement>`, such as `plastic_upright` or `plastic_lying`.
- **C**: Gemini judges the type and sets all six angles, one step at a time, from the wrist image. A safety layer clamps angles to the joint limits, shortens each move to **Largest move per step**, and refuses poses that would hit the table or the arm. The trial ends when Gemini reports done or at **Step limit**.

1. Connect Sim or Real and choose the wrist camera on the Home page.
2. Choose a Gemini model, its effort, and the group.
3. Under **Waste types and where each goes**, write one type per line with its place in parentheses, for example `plastic (the box labeled plastic)`. Group C hears these places in words.
4. Choose an optional look pose that plays first, then click **Run trial**.

Open **Prompt for Gemini** to edit the whole text Gemini reads for each group, for example to add or remove the robot description and kinematics table for Group C. Words in braces such as `{options}`, `{places}`, `{current_angles}`, and `{history}` are filled in each time, and the box lists them. Edits are saved in `results/prompts.json`, and **Reset prompts to default** restores the defaults. **Last message sent to Gemini** shows the filled-in message.

The model list has only models with a Gemini API free tier, and **Effort** offers the thinking levels each model accepts. **Start recording** and **Stop recording** save `results/recordings/<time>.mp4` from the wrist camera and a CSV of the six joint angles at about 10 Hz, labeled with the group and trial status. Recording runs independently of trials. Git ignores `results/`.

## Gemini key (optional)

1. Open **Gemini settings**, enter your API key, and click **Save API key**.
2. The dashboard reuses the key on future launches. Save a new key to replace it.

The key is stored locally in `.env`, which Git ignores.

## Find the arm port and calibrate

1. In **Real hardware → Find port and calibrate**, click **Start port detection** while the arm USB cable is connected.
2. Unplug only the arm USB cable and click **Check after unplugging USB**. Reconnect the cable once the dashboard selects the port.
3. Enter your **Calibration ID**, support the arm, then click **Start calibration**. Choose **Redo calibration** if prompted. Set each joint near its middle position, then click **Record middle position and start range sweep**. Move each joint through both ends of its range while watching MIN and MAX, then click **Finish range sweep and save**.
4. When calibration finishes, use the same port and ID to connect. The `oscar` ID uses `calibration/oscar.json`. Follow LeRobot's prompt to redo or reuse an existing calibration.

## Update the dashboard

1. Open **Repository update** and click **Pull latest changes**.
2. If tracked changes block the update, review the listed files. Check **Discard tracked changes** and click **Pull latest changes** again to set those edits aside in a Git stash.
3. After a successful update, stop the dashboard and restart it with `uv run --locked python tools/dashboard.py`. If the lockfile changed, `uv` syncs the dependencies on launch.

## Teach and replay

1. Connect in **Real**, support the arm, then open **Teach and replay** and click **Teach · release torque**. The arm joints go limp so you can move them by hand. The gripper keeps torque. Use **Open gripper**, **Close gripper**, or the **Gripper** slider to set it.
2. Click **Capture pose and append step**. Poses are named `pose_1`, `pose_2`, and so on unless you type a name. **Grip** is checked automatically when the closed gripper stops on an object.
3. Edit **Move (s)**, **Hold (s)**, and **Grip** directly in the **Steps** table. Select a row, then use **Move up**, **Move down**, or **Delete step**. **Advanced: sequence JSON** shows the same sequence as text, and **Advanced: torque limits for new steps** sets the per-motor torque for the next captures.
4. Use **Save** or **Load** to work with JSON files under `sequences/`. Real playback requires the calibration ID recorded in the file.
5. Set **Playback speed (%)**, then click **Play steps above** to play the table, or **Play saved file by name** to play `sequences/<name>.json` without loading it. Playing or applying a pose during Teach holds the current pose first. Preview in Sim before playing on the real arm.

Each step ends when every joint is within 2° of its target, when the arm stops moving (for example, when the gripper closes on an object), or 2 seconds after the planned move. The sequence status shows any joint that stopped short. In a `grip` step the gripper is commanded past the taught angle so it squeezes the object.

Torque percentages act as per-motor limits during Real playback and respect the arm's existing limits. The previous limits are restored after playback. **Stop sequence** stops sending new motion targets and leaves torque enabled. Sim previews the path without modeling torque.
