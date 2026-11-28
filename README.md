# J.A.R.V.I.S — AI Desktop Assistant

A next-generation Python Jarvis desktop assistant built on **CodeWithHarry's Jarvis AI tutorial** and upgraded with a **Holographic Command Center + Talking Body + Mini-Orb HUD**, **Autonomous Multi-Step AI Planner**, **Proactive Health Monitoring & Global Hotkeys**, **Voice Studio (SAPI5 + Pitch + Neural HD Voices)**, a **Universal Multi-AI Engine** (Gemini, OpenAI, Groq, OpenRouter, Claude, DeepSeek, Ollama, Custom APIs), **Full Windows System Control**, **OpenCV Camera Support**, and **1-Hand & 2-Hand MediaPipe Finger Tracking**.

## Key Features

1. **Holographic Command Center, Talking Body & Mini-Orb (`jarvis/body_gui.py`, `jarvis/speech.py`)**
   - **Animated Holographic Body**: Cybernetic armored bust, blinking scanning eyes, pulsing Arc Reactor core, rotating orbital rings, real-time lip-sync mouth visualizer, and **16-bar live microphone waveform equalizer**!
   - **Floating Mini-Orb HUD**: Click `Mini Orb` (or press `Ctrl+Alt+M` / say `"mini mode"`) to shrink Jarvis into a sleek always-on-top compact desktop orb; press **`Ctrl+Alt+J`** anywhere in Windows to summon Jarvis immediately.
   - **5-Tab Command Center**: Switch cleanly between `Chat & Agent`, `Voice & AI`, `Memory & Tasks`, `Schedules`, and `System` tabs.
   - **Voice Studio (10 Voice Personas)**: Switch between offline SAPI5 (`David`, `Jarvis Deep`, `Zira`, `Friday Soft`) and Neural HD (`Jarvis HD - UK Ryan`, `Atlas HD - US Guy`, `Friday HD - UK Sonia`, `Nova HD - US Aria`, `Arjun HD`, `Neerja HD`) with live Speed, Pitch, Volume, and Speech toggle.

2. **Autonomous Multi-Step AI Planner & Power Tools (`jarvis/agent_planner.py`, `jarvis/assistant_features.py`)**
   - **Multi-Step Agent Execution**: Handles compound goals automatically (`"check system status and my tasks, save a summary to desktop, and read it back"` or `"agent: ..."`) using iterative ReAct steps with live HUD progress telemetry and strict permission gating on high-risk actions.
   - **Webpage & File Summarizer**: `"summarize url https://..."`, `"summarize file C:/path/to/doc.txt"`.
   - **Persistent Recurring Schedules & Custom Routines**:
     - `"every 45 minutes remind me to drink water"` / `"daily at 09:00 run daily briefing"` / `"list schedules"`.
     - `"create routine study: volume 20; dark mode on; open obsidian"` / `"run routine study"`.
   - **Persistent Memory, Notes, Tasks, Timers, Weather & Screen Vision**: `"remember that ..."`, `"add task ..."`, `"set timer for 5 minutes"`, `"look at my screen"`, `"daily briefing"`.

3. **Proactive Intelligence & Full Windows Control (`jarvis/proactive_monitor.py`, `jarvis/system_control.py`, `jarvis/permissions.py`)**
   - **Proactive Health Monitor**: Rate-limited alerts for low unplugged battery or sustained CPU/RAM load (`"proactive alerts off/on"`).
   - **Full System Control (`high_risk_only` default safety)**: Per-app `pycaw` volume & mute, Start Menu/Registry app launcher, dark mode, power plans, virtual desktops, window pinning, hardware report, network diagnostics, clipboard/keyboard/mouse, and confirmation-gated destructive actions (`delete`, `kill`, `empty recycle bin`, `wifi`, `shutdown`, `run command`).

4. **Camera & 1-Hand / 2-Hand MediaPipe Finger Tracking (`jarvis/camera_vision.py`, `jarvis/hand_gestures.py`)**
   - **Index finger up**: Aim cursor & preview hovered app.
   - **Quick Thumb + Index pinch tap**: **Left Click** (2 fast taps = **Double Click**).
   - **Hold or drag Thumb + Index pinch**: Grab any window under your finger and move it seamlessly across screens (with Aero edge-snap on release).
   - **Two-Hand Pinch Spread/Contract**: Pinch with BOTH hands simultaneously and move them apart/together to dynamically **resize** the foreground application window!
   - **Thumb + Middle pinch**: **Right Click** | **Index + Middle up**: Scroll | **3-finger hold**: Switch Window Move / Air Mouse mode | **Open Palm / Fist**: Safe release.

## Installation & Setup

```powershell
git clone https://github.com/kshitijmaurya209-cloud/J.A.R.V.I.S.git
cd J.A.R.V.I.S

# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Configure API keys & preferences (never commit your .env file)
copy .env.example .env
# Edit .env to add GEMINI_API_KEY / OPENAI_API_KEY / etc., or run:
.\.venv\Scripts\python.exe main.py --setup-ai
```

## Quick Start

```powershell
# Launch Jarvis with Holographic Talking Body + Voice Studio + Live Mic/Chat
.\.venv\Scripts\python.exe main.py
# Or double-click run_jarvis.bat

# Launch Talking Body in Text Mode (type inside Jarvis window)
.\.venv\Scripts\python.exe main.py --text

# Launch with Finger Tracking active immediately
.\.venv\Scripts\python.exe main.py --gestures

# Terminal-only mode (no GUI window)
.\.venv\Scripts\python.exe main.py --cli
```

## Voice & Microphone Commands
- `list mics`, `use mic realtek` / `use mic plantronics`, `test mic`, `set mic sensitivity 1.5`
- `mini mode` / `full mode`, `proactive alerts off` / `on`

## Download Single-File Package (< 25 MB) & Website

- **Direct Single-File ZIP Download (~6 MB, under 25 MB limit)**: Download from GitHub (`https://github.com/kshitijmaurya209-cloud/J.A.R.V.I.S/archive/refs/heads/main.zip`) or build locally for any 25 MB-capped file host:
  ```powershell
  .\.venv\Scripts\python.exe scripts\build_single_file.py
  # Outputs dist\J.A.R.V.I.S-v3.0.zip (~6 MB)
  ```
- **Download Webpage (`docs/index.html`)**: Enable **GitHub Pages** (`Settings -> Pages -> Branch: main -> Folder: /docs`) or host `docs/index.html` anywhere to give visitors a one-click download page.
- After extracting the ZIP on Windows, double-click **`run_jarvis.bat`** to auto-install dependencies and launch Jarvis.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
