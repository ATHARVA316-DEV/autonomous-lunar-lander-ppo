<div align="center">

# 🚀 Autonomous Lunar Lander

**Closed-loop spacecraft landing trained on `LunarLander-v3` with PPO and custom potential-based reward shaping — zero hardcoded flight rules.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-1B5E20)
![Stable-Baselines3](https://img.shields.io/badge/SB3-PPO-0F766E)
![Safe Landings](https://img.shields.io/badge/Safe%20Landings-97%25%20(100%20Unseen%20Seeds)-16A34A)
![Stochastic Score](https://img.shields.io/badge/Stochastic%20Avg-244.8%20pts-2563EB)

[Architecture](#-architecture--control-pipeline) ·
[Reward Design](#-reward-engineering--debugging-log) ·
[Benchmarks](#-benchmarks--training-progression) ·
[Quick Start](#-quick-start) ·
[CLI Reference](#-cli-reference) ·
[Robotics & Limitations](#-sim-to-real-context--limitations)

</div>

![Autonomous LunarLander-v3 safe landing demo](./lunar_lander_demo.gif)

*Recorded evaluation run (`seeds 100–104`): **212.2 pts** · `SAFE LANDING` · 303 frames · zero hardcoded control rules*

---

## Highlights

| Overall Deterministic | Unseen 100-Seed Test (Det) | Stochastic Duty-Cycle Mode | Training Efficiency |
| :---: | :---: | :---: | :---: |
| **127 / 130 (97.7%)** | **97 / 100 (97%)** | **244.8 avg · 171.9 fuel** | **~6.1 min on CPU** |
| Across 4 disjoint seed suites | 2 crashes · 1 timeout · 199.7 avg | 96 / 100 safe · 0 timeouts · 355 steps | 1,000,000 steps · `n_envs=16` |

I built this project to explore end-to-end reinforcement learning for continuous-dynamics spacecraft control using only a discrete thruster interface. Instead of writing hand-tuned `if/else` stabilization rules, I wrapped `LunarLander-v3` in a custom reward-shaping layer (`CustomRewardWrapper`), trained a two-layer MLP policy with Stable-Baselines3 **PPO**, systematically debugged three major failure modes (reward hacking, terminal impact-deceleration leakage, and grounded thruster jitter / `argmax` collapse), and locked in the best model via success-first multi-seed validation checkpointing.

---

## 🏗 Architecture & Control Pipeline

```mermaid
flowchart LR
    ENV["LunarLander-v3 (x16 parallel envs)"] -->|"8D state vector"| POL["PPO Policy MLP (8 -> 128 -> 128 -> 4)"]
    POL -->|"4 discrete thruster actions"| ENV
    ENV -->|"raw obs, term, native reward"| REW["CustomRewardWrapper (potential deltas + penalties)"]
    REW -->|"shaped reward"| PPO["PPO Update (batch 128, 5 epochs, LR 3e-4 -> 1e-5)"]
    PPO --> POL
    POL -->|"every 40k steps"| VAL["20-Seed Deterministic Validation (seeds 1000-1019)"]
    VAL -->|"success-first best"| CKPT["lunar_lander_ppo.zip"]
```

### State & Action Space

<details open>
<summary><strong>Observation Vector (8 continuous values) &amp; Discrete Actions (4 thrusters)</strong></summary>

| Index | State Variable | Description |
| :---: | :--- | :--- |
| `0` | `x` | Horizontal position relative to landing pad (`0` = centered) |
| `1` | `y` | Vertical altitude above the landing pad |
| `2` | `vx` | Horizontal velocity |
| `3` | `vy` | Vertical velocity |
| `4` | `angle` | Craft tilt angle in radians (`0` = upright) |
| `5` | `angular_vel` | Scaled rotational velocity |
| `6` | `left_leg` | Ground contact indicator (`1.0` if touching, else `0.0`) |
| `7` | `right_leg` | Ground contact indicator (`1.0` if touching, else `0.0`) |

| Action ID | Thruster Command | Fuel Cost / Frame |
| :---: | :--- | :---: |
| `0` | Idle (no thrust) | `0.00` |
| `1` | Fire left orientation thruster | `-0.03` |
| `2` | Fire main (bottom) engine | `-0.30` |
| `3` | Fire right orientation thruster | `-0.03` |

</details>

### PPO Configuration

Exact hyperparameters used for the shipped checkpoint (`lunar_lander_ppo.zip`, 1,000,000 steps):

| Hyperparameter | Value | Notes |
| :--- | :--- | :--- |
| Policy network | `MlpPolicy` (`net_arch=[128, 128]`) | Upgraded from default `[64, 64]` for tighter multi-axis control |
| Parallel environments | `n_envs=16` | Used for shipped model (`train_lunar_lander.py` CLI default is `8`) |
| Rollout length (`n_steps`) | `1024` | `16 × 1024 = 16,384` transitions per PPO update |
| Batch size / epochs | `batch_size=128`, `n_epochs=5` | Smooth mini-batch gradient updates |
| Discount / GAE | `gamma=0.999`, `gae_lambda=0.98` | Long-horizon credit assignment for descent + touchdown |
| Clip range | `clip_range=0.2` | Standard PPO surrogate objective clipping |
| Entropy coefficient | `ent_coef=0.0` | Sharpens action logits for clean deterministic engine shutoff |
| Learning rate | Linear `3e-4 → 1e-5` | `linear_lr_schedule(p) = 3e-4 * (0.033 + 0.967 * p)` |
| Checkpointing | Every `40,000` steps (`val_episodes=20`) | Ranked by `(safe_landing_rate, avg_native_score)` on `seeds 1000–1019` |
| Device / seed | `cpu` (`torch.set_num_threads(4)`), `seed=42` | Reproducible CPU-only training (~365 s total) |

---

## 🎯 Reward Engineering & Debugging Log

Handcoding flight logic breaks down quickly under coupled rigid-body physics: firing a side thruster to cancel tilt simultaneously induces horizontal drift away from the pad. Instead, `CustomRewardWrapper` defines a dense objective that scores state transitions every frame without dictating how to fly.

### `RewardConfig` Weights

| Parameter | Default | Role |
| :--- | :---: | :--- |
| `distance_scale` | `100.0` | Potential delta rewarding progress toward pad `(0, 0)` |
| `speed_scale` | `100.0` | Potential delta rewarding reduction in linear speed `hypot(vx, vy)` |
| `angle_scale` | `100.0` | Potential delta rewarding reduction in tilt `abs(angle)` |
| `leg_contact_bonus` | `10.0` | Potential delta for landing-leg touchdown (`leg1 + leg2`) |
| `upright_angle_deg` | `20.0°` | Tilt threshold defining upright posture |
| `upright_bonus` | `+0.02` | Per-frame bonus while `abs(angle) < 20°` |
| `tilted_penalty` | `-0.05` | Per-frame penalty while tilted `>= 20°` |
| `main_engine_penalty` | `-0.30` | Fuel penalty per main-engine frame |
| `side_engine_penalty` | `-0.03` | Fuel penalty per side-thruster frame |
| `grounded_burn_penalty` | `-0.15` | Extra penalty for firing any thruster while both legs touch the pad |
| `time_penalty` | `-0.05` | Per-timestep penalty (net `-0.03/frame` upright) to discourage stalling |
| `safe_landing_bonus` | `+100.0` | Terminal **overwrite** on safe landing |
| `crash_penalty` | `-100.0` | Terminal **overwrite** on crash or out-of-bounds |

> **Fuel metric:** Evaluation logs report weighted fuel units (`main_engine_frames × 1.0 + side_thruster_frames × 0.1`) alongside raw thruster-firing frame counts.

### Engineering Failure Modes Debugged

| Issue | Root Cause | Fix | Outcome |
| :--- | :--- | :--- | :--- |
| **Hovering timeouts** *(reward hacking)* | Earlier weights (`+0.05` upright vs. `-0.05` time = `0.00/frame`) removed any urgency to descend, causing the craft to hover until the 1,000-step limit. | Switched to potential-based progress deltas plus net `-0.03/frame` upright (`+0.02` upright, `-0.05` time). | Eliminated persistent hovering; crisp descents without rushing crashes. |
| **Crash-frame reward leakage** | Adding `-100` on top of the speed-reduction delta meant slamming into the pad and jumping to `speed = 0` awarded a fake `+100` to `+150` "slowing down" bonus on impact. | Changed terminal step logic to **overwrite** `shaped_reward` (`+100` / `-100`), matching Gymnasium semantics. | Clean crash signal; eliminated hard-landing incentive bug. |
| **Touchdown jitter & `argmax` collapse** | High entropy (`ent_coef=0.01` / `0.002`) kept firing micro-bursts on the pad and encouraged soft duty-cycle probabilities (`P(main) ≈ 0.55`) that collapsed under `deterministic=True`. | Lowered `ent_coef` to `0.0` and added `grounded_burn_penalty=-0.15` when both legs are grounded. | Training curve surged from `0–15%` to **`95–100%`**; deterministic unseen success hit **`97/100`**. |

---

## 📊 Benchmarks & Training Progression

In Gymnasium `LunarLander-v3`, an average native score of **200+** is considered **solved**. Every model evaluation below tracks the **unmodified native Gymnasium score** so shaped-reward tuning can never inflate reported results.

### Multi-Suite Verification (`lunar_lander_ppo.zip`, 1,000,000 steps)

| Test Suite | Mode | Seeds | Episodes | Avg Native Score | Safe Landings | Crashes / Timeouts | Avg Fuel Used |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Validation checkpoint | Deterministic | `1000–1019` | 20 | **212.3** | **20 / 20 (100%)** | 0 / 0 | — |
| `train_lunar_lander.py` eval | Deterministic | `100–104` | 5 | **204.3** *(shaped: 187.4)* | **5 / 5 (100%)** | 0 / 0 | 311.8 units *(456 burns)* |
| `play.py` playback | Deterministic | `200–204` | 5 | **204.9** | **5 / 5 (100%)** | 0 / 0 | 309.6 units |
| Unseen 100-seed benchmark | Deterministic | `0–99` | 100 | **199.7** *(median 207.7)* | **97 / 100 (97%)** | 2 / 1 | 308.7 units *(582 steps)* |
| Unseen 100-seed benchmark | Stochastic (`--stochastic`) | `0–99` | 100 | **244.8** *(median 253.0)* | **96 / 100 (96%)** | 4 / 0 | **171.9 units *(355 steps)*** |

### Before vs. After Optimization (`seeds 0–99` unseen benchmark)

| Metric | Baseline *(800k, `ent_coef=0.01`, `[64, 64]`)* | Final *(1M, `ent_coef=0.0`, `[128, 128]`)* | Delta |
| :--- | :---: | :---: | :---: |
| **Safe landings (deterministic)** | 93 / 100 (93%) | **97 / 100 (97%)** | **+4 pts (failures cut by 57%)** |
| **Hovering timeouts (deterministic)** | 5 | **1** | **−80%** |
| **Avg native score (det / stochastic)** | 197.9 / — | **199.7 / 244.8** | **+1.8 det · +46.9 stoch** |
| **Avg landing steps (det / stochastic)** | 600 / — | **582 / 355** | **−3% det · −41% stoch** |
| **Avg fuel used (det / stochastic)** | 324.7 / — | **308.7 / 171.9** | **−5% det · −47% stoch** |
| **Training curve safe-landing rate** | 0–15% | **95–100%** | **Clean convergence** |

### Learning Curve

![LunarLander-v3 PPO Training Progress](./training_progress.png)

> **Deterministic vs. Stochastic Thrust Tradeoff:** Because discrete `LunarLander-v3` thrusters are strictly ON/OFF with no throttle, `--stochastic` sampling acts like a smooth duty cycle — landing **39% faster** (`355` vs. `582` steps) with **44% less fuel** (`171.9` vs. `308.7` units) and a higher mean score (`244.8`, max `303.5`). Deterministic (`argmax`) mode defaults to slightly more conservative bursts, trading speed and fuel for higher landing reliability (`97%` vs. `96%`).

### Per-Episode Logs

<details>
<summary><strong><code>train_lunar_lander.py</code> evaluation — <code>seeds 100–104</code> (deterministic)</strong></summary>

| Ep | Native Score | Shaped Score | Fuel Used | Steps | Outcome |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 179.1 | 162.5 | 309.7 | 556 | `SAFE LANDING` |
| 2 | 209.9 | 193.1 | 320.1 | 560 | `SAFE LANDING` |
| 3 | 209.9 | 193.8 | 297.1 | 540 | `SAFE LANDING` |
| 4 | 212.2 | 194.8 | 316.4 | 580 | `SAFE LANDING` |
| 5 | 210.2 | 192.7 | 315.8 | 583 | `SAFE LANDING` |

</details>

<details>
<summary><strong><code>play.py</code> playback — <code>seeds 200–204</code> (deterministic &amp; stochastic smoke test)</strong></summary>

Deterministic (`python play.py --episodes 5`):

| Ep | Native Score | Fuel Used | Steps | Outcome |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 255.1 | 303.5 | 563 | `SAFE LANDING` |
| 2 | 243.4 | 303.0 | 507 | `SAFE LANDING` |
| 3 | 167.8 | 301.2 | 539 | `SAFE LANDING` |
| 4 | 122.4 | 339.4 | 800 | `SAFE LANDING` |
| 5 | 235.6 | 300.9 | 520 | `SAFE LANDING` |

Stochastic (`python play.py --episodes 3 --stochastic`):

| Ep | Native Score | Fuel Used | Steps | Outcome |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 291.2 | 172.9 | 360 | `SAFE LANDING` |
| 2 | 273.1 | 178.0 | 309 | `SAFE LANDING` |
| 3 | 224.1 | 175.8 | 360 | `SAFE LANDING` |

</details>

---

## 📁 Project Layout

```text
lunar_rocket/
├── train_lunar_lander.py    # Training pipeline, CustomRewardWrapper, validation checkpointing, plotting & GIF export
├── play.py                  # Standalone playback utility (deterministic or --stochastic)
├── lunar_lander_ppo.zip     # Shipped best PPO checkpoint (1,000,000 steps)
├── training_progress.png    # Generated two-panel training curve (reward, milestones, success %, fuel)
├── lunar_lander_demo.gif    # Recorded evaluation landing (212.2 pts, SAFE LANDING)
├── requirements.txt         # Python dependencies
└── README.md
```

**Tech Stack:** Python 3.10+ (verified on Python 3.12.6 / Windows 11) · `gymnasium[box2d]` · `stable-baselines3[extra]` · `torch` (CPU) · `matplotlib` · `imageio` · `pillow`.

---

## ⚡ Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows (CMD / PowerShell)
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Watch the trained lander live (no retraining needed)
python play.py                 # Default deterministic mode (97% on 100 unseen seeds)
python play.py --stochastic    # Duty-cycle sampling (~245 avg score, 44% less fuel)
```

---

## 🛠 CLI Reference

### `train_lunar_lander.py`

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--timesteps` | `int` | `600000` | Total environment steps across all parallel workers |
| `--n-envs` | `int` | `8` | Number of parallel `LunarLander-v3` workers |
| `--reward-mode` | `shaped` \| `native` | `shaped` | Toggle `CustomRewardWrapper` shaping vs. raw Gymnasium reward |
| `--eval-episodes` | `int` | `5` | Number of post-training evaluation episodes |
| `--no-render` | flag | off | Disable the Pygame window during post-training evaluation |
| `--record-gif` | flag | off | Export the best evaluation landing as an animated GIF |
| `--model-path` | `str` | `lunar_lander_ppo` | Output path prefix for saving/loading the `.zip` checkpoint |
| `--plot-path` | `str` | `training_progress.png` | Output path for the two-panel training curve |
| `--gif-path` | `str` | `lunar_lander_demo.gif` | Output path for the recorded demo GIF |

### `play.py`

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model-path` | `str` | `lunar_lander_ppo` | Path prefix of the saved PPO `.zip` model |
| `--episodes` | `int` | `5` | Number of playback episodes |
| `--stochastic` | flag | off | Sample actions instead of `argmax` for duty-cycle thrust |
| `--no-render` | flag | off | Run headless and print per-episode metrics only |
| `--record-gif` | `str` | `None` | Save the best playback landing as a GIF to the given path |

### Reproducible Experiments

```bash
# Reproduce the exact shipped 1M-step checkpoint and artifacts
python train_lunar_lander.py --timesteps 1000000 --n-envs 16 --no-render --record-gif

# Compare custom shaping against Gymnasium's raw reward
python train_lunar_lander.py --reward-mode native --model-path lunar_lander_native --plot-path training_native.png --no-render

# Export a fresh stochastic-mode landing GIF
python play.py --episodes 5 --stochastic --record-gif lunar_lander_stochastic.gif
```

---

## 🌐 Sim-to-Real Context & Limitations

The workflow implemented here — **parallel physics simulation → PPO policy → reward shaping → multi-seed validation** — mirrors the core loop used in modern robotics control pipelines (including humanoid robots like Tesla Optimus and legged quadrupeds). Running thousands of parallel environments in simulation allows policies to absorb millions of failed trials with zero hardware risk, while reward shaping balances stability, goal tracking, and energy efficiency before transferring via domain randomization (friction, mass, gravity, and sensor noise).

**Known limitations:**
- `LunarLander-v3` is a simplified 2D Box2D simulation with idealized sensors and zero wind, fuel slosh, actuator lag, or 3D aerodynamics.
- Real launch vehicles (e.g., Falcon 9) rely on deterministic classical guidance and control — convex optimization, PID/LQR controllers, and Kalman filters — because safety-critical flight hardware requires formal stability guarantees, full interpretability, and certification pathways that a neural network policy alone does not provide.
- The shipped checkpoint achieves **97%** safe landings deterministically (`seeds 0–99`); the remaining edge cases consist of `2` crashes and `1` slow-settling timeout.
