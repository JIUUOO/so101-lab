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
2. Select **Sim** or **Real**, then click **Connect / switch**. For **Real**, enter the serial port and LeRobot calibration ID first.
3. Adjust the six joint sliders and click **Apply pose**. In **Sim**, the preview animates the move and traces the gripper path in cyan.
4. Click **Capture wrist image** to take a snapshot. In **Real**, select the wrist camera index first.
5. To analyze the snapshot, set `GEMINI_API_KEY` before starting the dashboard, edit the prompt, then click **Send snapshot and prompt to Gemini**. The response appears under **Result**.
6. Click **Disconnect** when finished. Disconnecting the real arm releases motor torque.
