# ROYALE-MIND — Autonomous Real-Time Clash Royale AI

**Problem Statement PS-AI-02: Build and Train a Deep Learning Model From Scratch to Play Clash Royale.**

ROYALE-MIND is a complete, original real-time strategy game and PyTorch deep reinforcement learning system built from scratch. Players battle a genuine neural-network AI in real time, train models through a 5-stage learning pipeline (Random Baseline -> Teacher Demonstrations -> Imitation Learning -> PPO RL -> Self-Play & Held-Out Evaluation), inspect live telemetry on a React + FastAPI dashboard, and test a modular Mode B real-game computer vision companion.

---

## System Architecture

1. **Deterministic Simulation Engine (`game/`)**
   - 20 Hz fixed-timestep simulation (`TICK_DT = 0.05s`) strictly decoupled from Pygame graphics.
   - Canonical player-perspective `get_state(player_id)` supporting headless multi-thousand-step training, `reset(seed)`, `step(action)`, `render()`, and `close()`.
   - Full Gymnasium interface (`game/environment.py`).
   - 8 original balanced cards: **Knight**, **Archers**, **Giant**, **Skeleton Squad**, **Fireball**, **Iron Sentinel**, **Spear Raiders**, **Cyclone Warden**.
   - 4-card cycling hand + next-card queue, river + dual bridges pathfinding, Princess & King tower mechanics, pocket deployment unlocks, double elixir, and sudden-death overtime.

2. **Neural Network & Observation System (`agent/`)**
   - Standardized `(12, 32, 18)` multi-channel spatial grid + `30`-feature normalized structured vector + `5`-token card ID embeddings.
   - Compact PyTorch CNN + MLP Actor-Critic (`RoyaleMindNetwork`, ~396k trainable parameters, ~1.51 MB) trained from random initialization with zero pretrained backbones.
   - Autoregressive factorized masked action heads (`action_type -> card_slot -> y_bin -> x_bin`) guaranteeing 0% illegal actions.
   - Non-blocking background `RealTimeAIPlayer` inference worker with timeout fallback and explicit labeling (`UNTRAINED` vs trained checkpoint vs `Scripted Baseline`).

3. **5-Stage Learning System (`training/`)**
   - **Stage 1**: Random Policy Baseline Evaluation (`logs/stage1_random_eval.json`)
   - **Stage 2**: Transparent Teacher Strategies (`defensive`, `offensive`, `balanced`, `resource`), Demonstration Dataset Generation (`datasets/teacher_demos.npz`), and Imitation Learning (`checkpoints/imitation_best.pt`)
   - **Stage 3**: Clipped PPO Reinforcement Learning with GAE (`gamma=0.99`, `gae_lambda=0.95`, `clip=0.2`, `lr=3e-4`)
   - **Stage 4**: Historical Self-Play Opponent Pool (`checkpoints/pool/`, `checkpoints/self_play_latest.pt`, `checkpoints/ppo_best.pt`)
   - **Stage 5**: Held-Out Evaluation Suite (`logs/stage5_final_eval.json`)

4. **Mode B — Real Clash Royale AI Companion (`vision/`)**
   - Modular perception pipeline using OpenCV, MSS PC capture, Android ADB screencap, and image upload.
   - Reports detection confidence and explicit uncertainty rather than fabricating classifications.
   - **Safety**: Automatic input injection is strictly disabled (`AUTO_INPUT_ENABLED = False`).

5. **Web Dashboard & Training Lab (`backend/`, `frontend/`)**
   - FastAPI REST + WebSocket backend (`backend/main.py`).
   - React + Vite dark gaming dashboard (`frontend/`) with interactive Web Battle Canvas, Live Training Lab controls & SVG curves, AI Evaluation & Deployment Heatmap analysis, and Mode B Vision Overlay viewer.

---

## Windows Launch Instructions

Open PowerShell inside `ROYALE-MIND`:

```powershell
cd C:\Users\Deepak\.gemini\antigravity\scratch\ROYALE-MIND
```

### 1. Launch Desktop Pygame Arena (Playable Mode A)
```powershell
.venv\Scripts\python.exe main.py
```
Direct battle options:
```powershell
.venv\Scripts\python.exe main.py --mode arena --opponent neural
.venv\Scripts\python.exe main.py --mode arena --opponent baseline --strategy balanced
.venv\Scripts\python.exe main.py --mode arena --opponent ai_vs_ai
```

### 2. Run Genuine Training Pipeline (CLI)
```powershell
.venv\Scripts\python.exe main.py --mode train --stage full --demo-episodes 48 --ppo-updates 30 --eval-episodes 8
```
Individual stages: `--stage stage1 | stage2 | ppo | eval`

### 3. Launch Web Dashboard & Training Lab (FastAPI + React)
Terminal 1 (Backend API + WebSockets on port 8000):
```powershell
.venv\Scripts\python.exe main.py --mode server --port 8000
```
Terminal 2 (React + Vite Dev UI on port 5173, or open `http://127.0.0.1:8000` if `frontend/dist` is built):
```powershell
npm --prefix frontend run dev
```

### 4. Run Tests & Smoke Check
```powershell
.venv\Scripts\python.exe -m pytest tests -v
.venv\Scripts\python.exe scripts\smoke_test.py
```
