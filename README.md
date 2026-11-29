# SO-101 Lab

```bash
git submodule update --init
uv sync --locked
```

Run `uv run python tools/dashboard.py` and open the printed localhost URL. Select **Sim** and click **Connect / switch**, adjust the six joint sliders, then **Apply pose**. The web preview animates the move from the current simulated pose. The cyan line traces the gripper during the current move. Playback uses joint interpolation at a fixed camera angle. The scene also includes a simulated wrist camera. For **Real**, enter the serial port and calibration ID and connect. Sliders start from the measured pose. Changing targets disconnects the previous arm; disconnection releases torque.

**Capture wrist image** takes a snapshot from the simulated wrist camera or the selected local OpenCV camera index. Edit the prompt and click **Send snapshot and prompt to Gemini** to analyze that image using the `GEMINI_API_KEY` environment variable. Model responses are displayed as text. Use one operator/browser at a time.
