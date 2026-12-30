"""
AI Rocket Lander (LunarLander-v3 + PPO)
=======================================
A beginner-friendly, resume-ready Reinforcement Learning project that trains
a neural network (PPO with MlpPolicy) to land a spacecraft on the Moon using
reward shaping — with ZERO hardcoded flight rules.

Usage examples:
    python train_lunar_lander.py                     # Train 250k steps + watch 5 live landings
    python train_lunar_lander.py --timesteps 50000   # Quick beginner test run
    python train_lunar_lander.py --no-render --record-gif
    python train_lunar_lander.py --reward-mode native
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from typing import Any

# Use a non-interactive backend so plotting never blocks headless training.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import gymnasium as gym
import imageio.v2 as imageio
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env


@dataclass
class RewardConfig:
    """
    Tunable weights for frame-by-frame reward shaping.

    Why are the per-frame bonuses scaled differently from naive integers?
    -------------------------------------------------------------------
    If you literally gave +10 EVERY frame just for staying upright while
    burning fuel (-0.3) and paying a time penalty (-1.0), the AI would
    discover a classic "reward hack": hover upside-nothing in mid-air forever
    because +10 - 1 - 0.3 = +8.7 per frame beats landing once for +100!

    Similarly, a raw -1.0 time penalty every frame makes crashing on frame 10
    (-110) score better than landing safely on frame 250 (-150).

    Instead, we use:
      * Potential-based deltas (change in distance, speed, and tilt angle)
        so the agent only earns points for making PROGRESS, not stalling.
      * Small per-frame posture (+0.02 / -0.05) and efficiency (-0.05) terms
        giving net -0.03/frame when upright (-0.10/frame when tilted >= 20 deg)
        so hovering is discouraged without rushing into hard landings.
      * A grounded burn penalty (-0.15) whenever both legs touch the pad and
        a thruster still fires, so the rocket cuts engines cleanly and settles.
      * Terminal overwrite (+100 / -100) so crashing never earns a false
        "speed reduction" bonus from suddenly hitting zero velocity on impact.
    """

    # Potential-based shaping scales (derived from +2 distance, +5 speed, +10 upright concept)
    distance_scale: float = 100.0
    speed_scale: float = 100.0
    angle_scale: float = 100.0
    leg_contact_bonus: float = 10.0

    # Per-frame upright posture bonus/penalty (|angle| < 20 degrees)
    upright_angle_deg: float = 20.0
    upright_bonus: float = 0.02
    tilted_penalty: float = -0.05

    # Fuel usage penalties per thruster firing frame
    main_engine_penalty: float = -0.30
    side_engine_penalty: float = -0.03
    grounded_burn_penalty: float = -0.15

    # Per-timestep efficiency penalty
    time_penalty: float = -0.05

    # Terminal outcome bonuses/penalties
    safe_landing_bonus: float = 100.0
    crash_penalty: float = -100.0


class CustomRewardWrapper(gym.Wrapper):
    """
    Wraps Gymnasium's LunarLander-v3 to apply custom reward shaping and track
    per-episode metrics (native score, shaped score, fuel used, outcome).

    Observation vector (8 floats):
        [x, y, vx, vy, angle, angular_vel, left_leg_contact, right_leg_contact]

    Discrete actions (4 choices):
        0 = Do nothing
        1 = Fire left orientation thruster
        2 = Fire main (bottom) engine
        3 = Fire right orientation thruster
    """

    def __init__(
        self,
        env: gym.Env,
        config: RewardConfig | None = None,
        use_custom_shaping: bool = True,
    ) -> None:
        super().__init__(env)
        self.config = config or RewardConfig()
        self.use_custom_shaping = use_custom_shaping
        self.upright_threshold_rad = math.radians(self.config.upright_angle_deg)

        # Previous-step potential state
        self._prev_dist = 0.0
        self._prev_speed = 0.0
        self._prev_abs_angle = 0.0
        self._prev_legs = 0.0

        # Episode tracking accumulators
        self.episode_native_reward = 0.0
        self.episode_shaped_reward = 0.0
        self.episode_steps = 0
        self.main_fuel_steps = 0
        self.side_fuel_steps = 0
        self.landed_safely = False
        self.crashed = False

    def _compute_state_metrics(self, obs: np.ndarray) -> tuple[float, float, float, float]:
        x, y, vx, vy, angle, _ang_vel, leg1, leg2 = (float(v) for v in obs)
        dist = math.hypot(x, y)
        speed = math.hypot(vx, vy)
        abs_angle = abs(angle)
        legs = leg1 + leg2
        return dist, speed, abs_angle, legs

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        (
            self._prev_dist,
            self._prev_speed,
            self._prev_abs_angle,
            self._prev_legs,
        ) = self._compute_state_metrics(obs)

        self.episode_native_reward = 0.0
        self.episode_shaped_reward = 0.0
        self.episode_steps = 0
        self.main_fuel_steps = 0
        self.side_fuel_steps = 0
        self.landed_safely = False
        self.crashed = False
        return obs, info

    def step(
        self, action: int | np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        obs, native_reward, terminated, truncated, info = self.env.step(act)
        native_reward = float(native_reward)

        curr_dist, curr_speed, curr_abs_angle, curr_legs = self._compute_state_metrics(obs)

        # Track fuel consumption for reporting regardless of reward mode
        if act == 2:
            self.main_fuel_steps += 1
        elif act in (1, 3):
            self.side_fuel_steps += 1

        # Detect terminal landing/crash outcome from LunarLander-v3's ground-truth event
        if terminated:
            if native_reward >= 90.0:
                self.landed_safely = True
            elif native_reward <= -90.0:
                self.crashed = True

        # Compute custom shaped reward from state changes and actions
        cfg = self.config
        if self.landed_safely:
            shaped_reward = cfg.safe_landing_bonus
        elif self.crashed:
            # Overwrite (do not add speed-reduction potential on impact, which would
            # otherwise reward slamming into the ground for suddenly stopping!).
            shaped_reward = cfg.crash_penalty
        else:
            shaped_reward = 0.0
            # 1. Moving closer to landing pad at (0, 0)
            shaped_reward += cfg.distance_scale * (self._prev_dist - curr_dist)
            # 2. Reducing horizontal/vertical speed
            shaped_reward += cfg.speed_scale * (self._prev_speed - curr_speed)
            # 3. Reducing tilt + small upright posture bonus/penalty (< 20 degrees)
            shaped_reward += cfg.angle_scale * (self._prev_abs_angle - curr_abs_angle)
            if curr_abs_angle < self.upright_threshold_rad:
                shaped_reward += cfg.upright_bonus
            else:
                shaped_reward += cfg.tilted_penalty
            # 4. Touching down with landing legs
            shaped_reward += cfg.leg_contact_bonus * (curr_legs - self._prev_legs)
            # 5. Fuel burning penalty
            if act == 2:
                shaped_reward += cfg.main_engine_penalty
            elif act in (1, 3):
                shaped_reward += cfg.side_engine_penalty
            # Penalize wasting fuel once both legs are already grounded so the
            # rocket cuts engines cleanly and settles instead of bouncing/hovering.
            if curr_legs >= 2.0 and act != 0:
                shaped_reward += cfg.grounded_burn_penalty
            # 6. Per-timestep efficiency penalty
            shaped_reward += cfg.time_penalty

        # Update previous potential values
        self._prev_dist = curr_dist
        self._prev_speed = curr_speed
        self._prev_abs_angle = curr_abs_angle
        self._prev_legs = curr_legs

        # Update episode accumulators
        self.episode_steps += 1
        self.episode_native_reward += native_reward
        self.episode_shaped_reward += shaped_reward

        returned_reward = shaped_reward if self.use_custom_shaping else native_reward

        if terminated or truncated:
            # Weighted fuel units: main engine uses 1.0/frame, side thrusters use 0.1/frame
            fuel_used = self.main_fuel_steps * 1.0 + self.side_fuel_steps * 0.1
            info["custom_metrics"] = {
                "native_reward": self.episode_native_reward,
                "shaped_reward": self.episode_shaped_reward,
                "fuel_used": fuel_used,
                "main_fuel_steps": self.main_fuel_steps,
                "side_fuel_steps": self.side_fuel_steps,
                "total_burns": self.main_fuel_steps + self.side_fuel_steps,
                "steps": self.episode_steps,
                "landed_safely": self.landed_safely,
                "crashed": self.crashed,
            }

        return obs, returned_reward, terminated, truncated, info


def moving_average(values: list[float] | np.ndarray, window: int = 20) -> np.ndarray:
    """Compute a simple trailing moving average with partial windows at the start."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = np.mean(arr[start : i + 1])
    return out


def linear_lr_schedule(progress_remaining: float) -> float:
    """Start at 3e-4 and gently anneal down to 1e-5 so PPO stabilizes cleanly."""
    return 3e-4 * (0.033 + 0.967 * progress_remaining)


def fmt_pts(value: float, signed: bool = True) -> str:
    """Format a score with singular/plural 'pt'/'pts'."""
    rounded = abs(round(value))
    unit = "pt" if rounded == 1 else "pts"
    num = f"{value:+.0f}" if signed else f"{value:.0f}"
    return f"{num} {unit}"


class TrainingProgressCallback(BaseCallback):
    """
    Logs training progress every `log_freq` timesteps and continuously updates
    a publication/resume-ready training progress plot.
    """

    def __init__(
        self,
        log_freq: int = 5000,
        plot_path: str = "training_progress.png",
        rolling_window: int = 20,
        model_path: str | None = None,
        eval_freq: int = 25_000,
        val_episodes: int = 5,
        use_custom_shaping: bool = True,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.log_freq = log_freq
        self.plot_path = plot_path
        self.rolling_window = rolling_window
        self.model_path = model_path
        self.eval_freq = eval_freq
        self.val_episodes = val_episodes
        self.use_custom_shaping = use_custom_shaping
        self._next_log_step = log_freq
        self._next_eval_step = eval_freq

        # Best deterministic validation checkpoint tracking (seeds 1000..1004)
        self.best_val_score = -float("inf")
        self.best_val_success = -1.0
        self.best_val_step = 0
        self.saved_best = False

        # Per-episode history
        self.native_rewards: list[float] = []
        self.shaped_rewards: list[float] = []
        self.fuel_used: list[float] = []
        self.successes: list[float] = []
        self.ep_timesteps: list[int] = []
        self._start_time = time.time()

    def _run_validation_checkpoint(self) -> None:
        if not self.model_path:
            return
        val_env = CustomRewardWrapper(
            gym.make("LunarLander-v3"),
            use_custom_shaping=self.use_custom_shaping,
        )
        val_scores: list[float] = []
        val_successes: list[float] = []
        for ep in range(self.val_episodes):
            obs, _ = val_env.reset(seed=1000 + ep)
            done = False
            info: dict[str, Any] = {}
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _reward, terminated, truncated, info = val_env.step(int(action))
                done = terminated or truncated
            m = info["custom_metrics"]
            val_scores.append(float(m["native_reward"]))
            val_successes.append(1.0 if m["landed_safely"] else 0.0)
        val_env.close()

        val_native_mean = float(np.mean(val_scores))
        val_success_rate = float(np.mean(val_successes) * 100.0)

        if (val_success_rate, val_native_mean) > (self.best_val_success, self.best_val_score):
            self.best_val_score = val_native_mean
            self.best_val_success = val_success_rate
            self.best_val_step = int(self.num_timesteps)
            self.model.save(self.model_path)
            self.saved_best = True
            print(
                f"  >>> [val @ {self.num_timesteps:,}] "
                f"det avg={val_native_mean:.1f}, success={val_success_rate:.0f}% "
                f"— NEW BEST saved to {self.model_path}.zip"
            )
        else:
            print(
                f"  ... [val @ {self.num_timesteps:,}] "
                f"det avg={val_native_mean:.1f}, success={val_success_rate:.0f}% "
                f"(best: {self.best_val_success:.0f}% / {self.best_val_score:.1f} @ {self.best_val_step:,})"
            )

    def _on_training_start(self) -> None:
        self._start_time = time.time()
        print(
            f"{'Timesteps':>10} | {'Episodes':>8} | {'Avg Native':>10} | "
            f"{'Avg Shaped':>10} | {'Success %':>9} | {'Avg Fuel':>8} | {'Elapsed':>7}"
        )
        print("-" * 80)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])

        for done, info in zip(dones, infos):
            if done and "custom_metrics" in info:
                m = info["custom_metrics"]
                self.native_rewards.append(float(m["native_reward"]))
                self.shaped_rewards.append(float(m["shaped_reward"]))
                self.fuel_used.append(float(m["fuel_used"]))
                self.successes.append(1.0 if m["landed_safely"] else 0.0)
                self.ep_timesteps.append(int(self.num_timesteps))

        if self.num_timesteps >= self._next_log_step:
            self.log_and_plot()
            while self._next_log_step <= self.num_timesteps:
                self._next_log_step += self.log_freq

        if self.model_path and self.num_timesteps >= self._next_eval_step:
            self._run_validation_checkpoint()
            while self._next_eval_step <= self.num_timesteps:
                self._next_eval_step += self.eval_freq

        return True

    def log_and_plot(self) -> None:
        if not self.native_rewards:
            return
        w = self.rolling_window
        avg_native = float(np.mean(self.native_rewards[-w:]))
        avg_shaped = float(np.mean(self.shaped_rewards[-w:]))
        success_rate = float(np.mean(self.successes[-w:]) * 100.0)
        avg_fuel = float(np.mean(self.fuel_used[-w:]))
        elapsed = time.time() - self._start_time
        print(
            f"{self.num_timesteps:>10,} | {len(self.native_rewards):>8} | "
            f"{avg_native:>10.1f} | {avg_shaped:>10.1f} | "
            f"{success_rate:>8.1f}% | {avg_fuel:>8.1f} | {elapsed:>6.0f}s"
        )
        self.save_plot()

    def save_plot(self) -> None:
        n = len(self.native_rewards)
        if n < 2:
            return

        episodes = np.arange(1, n + 1)
        native = np.asarray(self.native_rewards, dtype=float)
        roll_native = moving_average(native, self.rolling_window)
        roll_success = moving_average(self.successes, self.rolling_window) * 100.0
        roll_fuel = moving_average(self.fuel_used, self.rolling_window)

        plt.rcParams.update({"font.size": 10})
        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(11, 7.2),
            sharex=True,
            gridspec_kw={"height_ratios": [1.45, 1.0]},
        )
        fig.patch.set_facecolor("#FFFFFF")

        # --- Top panel: Episode Reward Learning Curve ---
        ax1.set_facecolor("#F8FAFC")
        ax1.scatter(
            episodes,
            native,
            s=12,
            alpha=0.28,
            color="#64748B",
            edgecolors="none",
            label="Episode Native Score",
        )
        ax1.plot(
            episodes,
            roll_native,
            color="#2563EB",
            linewidth=2.4,
            label=f"{self.rolling_window}-Episode Moving Avg",
        )
        ax1.axhline(
            200,
            color="#16A34A",
            linestyle="--",
            linewidth=1.5,
            label="Solved Threshold (+200)",
        )
        ax1.axhline(0, color="#94A3B8", linestyle=":", linewidth=1.2)

        # Dynamic milestone callouts placed on actual data points
        y_min, y_max = float(np.min(native)), float(np.max(native))
        y_span = max(y_max - y_min, 200.0)

        # Milestone 1: Early crash (Attempt #1)
        ep1_idx = 0
        ax1.scatter([episodes[ep1_idx]], [native[ep1_idx]], color="#DC2626", s=55, zorder=5)
        ax1.annotate(
            f"Attempt #1: Crash\n({fmt_pts(native[ep1_idx], signed=False)})",
            xy=(episodes[ep1_idx], native[ep1_idx]),
            xytext=(episodes[ep1_idx] + max(n * 0.04, 3), min(native[ep1_idx] + 0.14 * y_span, -40)),
            fontsize=8.5,
            fontweight="bold",
            color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FEE2E2", ec="#DC2626", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
        )

        # Milestone 2: Mid-training improvement (first crossing >= 0 on rolling mean, else midpoint)
        cross_zero = np.where(roll_native >= 0.0)[0]
        if len(cross_zero) > 0 and cross_zero[0] > max(5, int(n * 0.08)):
            mid_idx = int(cross_zero[0])
        else:
            mid_idx = n // 2
        if mid_idx > ep1_idx + 5 and mid_idx < n - 5:
            ax1.scatter([episodes[mid_idx]], [roll_native[mid_idx]], color="#D97706", s=55, zorder=5)
            ax1.annotate(
                f"Attempt #{episodes[mid_idx]}: Improving\n(avg {fmt_pts(roll_native[mid_idx])})",
                xy=(episodes[mid_idx], roll_native[mid_idx]),
                xytext=(
                    max(1, episodes[mid_idx] - n * 0.24),
                    roll_native[mid_idx] - 0.26 * y_span,
                ),
                fontsize=8.5,
                fontweight="bold",
                color="#92400E",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec="#D97706", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1),
            )

        # Milestone 3: Successful landing (first rolling >= 200 or best late episode)
        solved_idxs = np.where(roll_native >= 200.0)[0]
        if len(solved_idxs) > 0:
            late_idx = int(solved_idxs[0])
            late_val = float(roll_native[late_idx])
            late_label = f"Attempt #{episodes[late_idx]}: Safe Landing\n(avg {fmt_pts(late_val)})"
        else:
            late_start = max(int(n * 0.6), 0)
            late_idx = late_start + int(np.argmax(native[late_start:]))
            late_val = float(native[late_idx])
            late_label = f"Attempt #{episodes[late_idx]}: Best Late Run\n({fmt_pts(late_val)})"

        if late_idx > mid_idx + 5 or n < 30:
            text_x = max(1.0, episodes[late_idx] - n * 0.34)
            text_y = max(late_val - 0.08 * y_span, 115.0)
            ax1.scatter([episodes[late_idx]], [late_val], color="#16A34A", s=60, zorder=5)
            ax1.annotate(
                late_label,
                xy=(episodes[late_idx], late_val),
                xytext=(text_x, text_y),
                fontsize=8.5,
                fontweight="bold",
                color="#166534",
                bbox=dict(boxstyle="round,pad=0.3", fc="#DCFCE7", ec="#16A34A", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.1),
            )

        ax1.set_title(
            f"LunarLander-v3 PPO Training Progress  ({self.num_timesteps:,} timesteps, {n} episodes)",
            fontsize=13,
            fontweight="bold",
            pad=10,
            color="#0F172A",
        )
        ax1.set_ylabel("Native Episode Score", fontweight="bold", color="#1E293B")
        ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
        ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

        # --- Bottom panel: Rolling Success Rate & Fuel Used ---
        ax2.set_facecolor("#F8FAFC")
        line1 = ax2.plot(
            episodes,
            roll_success,
            color="#16A34A",
            linewidth=2.2,
            label=f"Success Rate ({self.rolling_window}-ep avg)",
        )
        ax2.set_ylabel("Safe Landing Rate (%)", fontweight="bold", color="#15803D")
        ax2.set_ylim(-5, 108)
        ax2.tick_params(axis="y", labelcolor="#15803D")
        ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")

        ax2_right = ax2.twinx()
        line2 = ax2_right.plot(
            episodes,
            roll_fuel,
            color="#EA580C",
            linewidth=2.0,
            linestyle="-.",
            label=f"Fuel Used ({self.rolling_window}-ep avg)",
        )
        ax2_right.set_ylabel("Avg Fuel Used (weighted units)", fontweight="bold", color="#C2410C")
        ax2_right.tick_params(axis="y", labelcolor="#C2410C")

        lines = line1 + line2
        labels = [ln.get_label() for ln in lines]
        ax2.legend(lines, labels, loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")
        ax2.set_xlabel("Training Episode", fontweight="bold", color="#1E293B")

        fig.tight_layout()
        fig.savefig(self.plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def make_env_fn(use_custom_shaping: bool, reward_config: RewardConfig):
    """Factory that creates a wrapped LunarLander-v3 instance for make_vec_env."""

    def _init() -> gym.Env:
        base_env = gym.make("LunarLander-v3")
        return CustomRewardWrapper(
            base_env,
            config=reward_config,
            use_custom_shaping=use_custom_shaping,
        )

    return _init


def train(
    total_timesteps: int = 600_000,
    n_envs: int = 8,
    reward_mode: str = "shaped",
    model_path: str = "lunar_lander_ppo",
    plot_path: str = "training_progress.png",
    log_freq: int = 5000,
    seed: int = 42,
) -> PPO:
    """Train a PPO agent on LunarLander-v3 and save the model and learning curve."""
    torch.set_num_threads(4)
    use_custom_shaping = reward_mode == "shaped"
    reward_config = RewardConfig()

    print("=" * 80)
    print("AI ROCKET LANDER — PPO TRAINING")
    print("=" * 80)
    print(f"Environment   : LunarLander-v3 (x{n_envs} parallel envs)")
    print(f"Reward mode   : {reward_mode} ({'custom reward shaping' if use_custom_shaping else 'native Gymnasium reward'})")
    print(f"Timesteps     : {total_timesteps:,}")
    print(f"Model output  : {model_path}.zip")
    print(f"Plot output   : {plot_path}")
    print("=" * 80)

    vec_env = make_vec_env(
        make_env_fn(use_custom_shaping, reward_config),
        n_envs=n_envs,
        seed=seed,
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs={"net_arch": [128, 128]},
        learning_rate=linear_lr_schedule,
        n_steps=1024,
        batch_size=128,
        n_epochs=5,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.0,
        clip_range=0.2,
        verbose=0,
        device="cpu",
        seed=seed,
    )

    callback = TrainingProgressCallback(
        log_freq=log_freq,
        plot_path=plot_path,
        model_path=model_path,
        eval_freq=40_000,
        val_episodes=20,
        use_custom_shaping=use_custom_shaping,
    )
    start_time = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    elapsed = time.time() - start_time

    # Ensure final stats & plot are always flushed even if total_timesteps % log_freq != 0
    callback.log_and_plot()
    # Run one final validation check before deciding whether to overwrite the best checkpoint
    callback._run_validation_checkpoint()

    if not callback.saved_best:
        model.save(model_path)
    vec_env.close()

    print("-" * 80)
    if callback.saved_best:
        print(
            f"Training complete in {elapsed:.1f}s! Kept best checkpoint from "
            f"{callback.best_val_step:,} steps (val avg={callback.best_val_score:.1f}, "
            f"success={callback.best_val_success:.0f}%) in '{model_path}.zip'."
        )
    else:
        print(f"Training complete in {elapsed:.1f}s! Model saved to '{model_path}.zip'.")
    print(f"Training plot saved to '{plot_path}'.")
    return model


def evaluate(
    model_path: str = "lunar_lander_ppo",
    eval_episodes: int = 5,
    render: bool = True,
    record_gif: bool = False,
    gif_path: str = "lunar_lander_demo.gif",
    reward_mode: str = "shaped",
    seed: int = 100,
) -> dict[str, Any]:
    """Evaluate a saved PPO model and optionally render live or export a demo GIF."""
    if record_gif:
        render_mode = "rgb_array"
    elif render:
        render_mode = "human"
    else:
        render_mode = None

    use_custom_shaping = reward_mode == "shaped"
    base_env = gym.make("LunarLander-v3", render_mode=render_mode)
    env = CustomRewardWrapper(base_env, use_custom_shaping=use_custom_shaping)
    model = PPO.load(model_path)

    print("\n" + "=" * 80)
    print(f"EVALUATING SAVED MODEL: {model_path}.zip ({eval_episodes} episodes)")
    print("=" * 80)
    print(
        f"{'Ep':>3} | {'Native Score':>12} | {'Shaped Score':>12} | "
        f"{'Fuel Used':>9} | {'Steps':>5} | {'Outcome'}"
    )
    print("-" * 80)

    native_scores: list[float] = []
    shaped_scores: list[float] = []
    fuels: list[float] = []
    total_burns_list: list[int] = []
    successes: list[bool] = []

    best_gif_score = -float("inf")
    best_gif_landed = False
    best_gif_frames: list[np.ndarray] = []

    for ep in range(eval_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        frames: list[np.ndarray] = []
        step_idx = 0

        if record_gif:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

        info: dict[str, Any] = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            step_idx += 1

            # Capture every 2nd frame for a smooth, lightweight 25 FPS GIF
            if record_gif and (step_idx % 2 == 0 or done):
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

        m = info["custom_metrics"]
        n_score = float(m["native_reward"])
        s_score = float(m["shaped_reward"])
        fuel = float(m["fuel_used"])
        burns = int(m["total_burns"])
        steps = int(m["steps"])
        landed = bool(m["landed_safely"])
        crashed = bool(m["crashed"])

        outcome = "SAFE LANDING" if landed else ("CRASH" if crashed else "TIMEOUT")
        print(
            f"{ep + 1:>3} | {n_score:>12.1f} | {s_score:>12.1f} | "
            f"{fuel:>9.1f} | {steps:>5} | {outcome}"
        )

        native_scores.append(n_score)
        shaped_scores.append(s_score)
        fuels.append(fuel)
        total_burns_list.append(burns)
        successes.append(landed)

        # Keep the best safe landing (or highest-scoring run if none landed)
        if record_gif and frames:
            is_better = (landed and not best_gif_landed) or (
                landed == best_gif_landed and n_score > best_gif_score
            )
            if is_better:
                best_gif_landed = landed
                best_gif_score = n_score
                # Pause slightly on the final frame so viewers can see the landing
                best_gif_frames = frames + [frames[-1]] * 12

    env.close()

    avg_native = float(np.mean(native_scores))
    avg_shaped = float(np.mean(shaped_scores))
    success_count = sum(successes)
    success_rate = (success_count / eval_episodes) * 100.0
    avg_fuel = float(np.mean(fuels))
    avg_burns = float(np.mean(total_burns_list))

    print("-" * 80)
    print(f"Average Native Reward : {avg_native:.1f}  (200+ = solved / great landing)")
    print(f"Average Shaped Reward : {avg_shaped:.1f}")
    print(f"Success Rate          : {success_count}/{eval_episodes} ({success_rate:.0f}%)")
    print(f"Average Fuel Used     : {avg_fuel:.1f} weighted units ({avg_burns:.0f} thruster frames)")
    print("=" * 80)

    if record_gif and best_gif_frames:
        imageio.mimsave(gif_path, best_gif_frames, fps=25, loop=0)
        size_kb = os.path.getsize(gif_path) / 1024.0
        print(
            f"Demo GIF saved to '{gif_path}' "
            f"({len(best_gif_frames)} frames, {size_kb:.0f} KB, score={best_gif_score:.1f})."
        )

    return {
        "avg_native_reward": avg_native,
        "avg_shaped_reward": avg_shaped,
        "success_count": success_count,
        "eval_episodes": eval_episodes,
        "success_rate": success_rate,
        "avg_fuel_used": avg_fuel,
        "avg_thruster_burns": avg_burns,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PPO agent to land a rocket on LunarLander-v3."
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=600_000,
        help="Total training timesteps (default: 600000; try 50000 for a quick demo).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Number of parallel environments for faster CPU training (default: 8).",
    )
    parser.add_argument(
        "--reward-mode",
        choices=["shaped", "native"],
        default="shaped",
        help="Use custom reward shaping or native Gymnasium reward (default: shaped).",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes after training (default: 5).",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable the live Pygame window during evaluation.",
    )
    parser.add_argument(
        "--record-gif",
        action="store_true",
        help="Record the best evaluation landing as an animated GIF.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="lunar_lander_ppo",
        help="Path prefix for saving/loading the PPO model (default: lunar_lander_ppo).",
    )
    parser.add_argument(
        "--plot-path",
        type=str,
        default="training_progress.png",
        help="Output path for the training progress chart (default: training_progress.png).",
    )
    parser.add_argument(
        "--gif-path",
        type=str,
        default="lunar_lander_demo.gif",
        help="Output path for the evaluation demo GIF (default: lunar_lander_demo.gif).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        reward_mode=args.reward_mode,
        model_path=args.model_path,
        plot_path=args.plot_path,
    )
    evaluate(
        model_path=args.model_path,
        eval_episodes=args.eval_episodes,
        render=not args.no_render,
        record_gif=args.record_gif,
        gif_path=args.gif_path,
        reward_mode=args.reward_mode,
    )


if __name__ == "__main__":
    main()
