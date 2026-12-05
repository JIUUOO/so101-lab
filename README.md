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

## Gemini key (optional)

1. Open **Gemini settings**, enter your API key, and click **Save API key**.
2. The dashboard reuses the key on future launches. Save a new key to replace it.

The key is stored locally in `.env`, which Git ignores.

## Find the arm port and calibrate

1. In **Real hardware → Find port and calibrate**, click **Start port detection** while the arm USB cable is connected.
2. Unplug only the arm USB cable and click **Check after unplugging USB**. Reconnect the cable once the dashboard selects the port.
3. Enter your **Calibration ID**, support the arm, then click **Start calibration**. Follow the LeRobot prompts and use **Enter / continue** whenever they ask for Enter.
4. When calibration finishes, use the same port and ID to connect. The `oscar` ID uses `calibration/oscar.json`. Follow LeRobot's prompt to redo or reuse an existing calibration.

## Update the dashboard

1. Open **Repository update** and click **Pull latest changes**.
2. If tracked changes block the update, review the listed files. Check **Discard tracked changes** and click **Pull latest changes** again to set those edits aside in a Git stash.
3. After a successful update, stop the dashboard and restart it with `uv run --locked python tools/dashboard.py`. If the lockfile changed, `uv` syncs the dependencies on launch.
