"""
Watch the Trained LunarLander-v3 PPO Agent Land!
================================================
Loads the saved model without retraining and renders landings on screen
(or runs headless / exports a GIF).

Usage:
    python play.py                                   # Watch 5 live landings
    python play.py --episodes 3                      # Watch 3 live landings
    python play.py --stochastic                      # Faster duty-cycle thrust (~245 avg score)
    python play.py --record-gif lunar_lander_demo.gif
    python play.py --no-render --episodes 3          # Headless smoke test
"""

from __future__ import annotations

import argparse
import os

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO

from train_lunar_lander import CustomRewardWrapper


def play(
    model_path: str = "lunar_lander_ppo",
    episodes: int = 5,
    render: bool = True,
    record_gif: str | None = None,
    deterministic: bool = True,
    seed: int = 200,
) -> None:
    if record_gif:
        render_mode = "rgb_array"
    elif render:
        render_mode = "human"
    else:
        render_mode = None

    base_env = gym.make("LunarLander-v3", render_mode=render_mode)
    env = CustomRewardWrapper(base_env, use_custom_shaping=True)
    model = PPO.load(model_path)

    mode_label = "deterministic (argmax)" if deterministic else "stochastic (duty-cycle sampling)"
    print(f"Loaded model '{model_path}.zip' [{mode_label}] — running {episodes} episode(s)...\n")
    print(f"{'Ep':>3} | {'Native Score':>12} | {'Fuel Used':>9} | {'Steps':>5} | {'Outcome'}")
    print("-" * 58)

    scores: list[float] = []
    fuels: list[float] = []
    successes: list[bool] = []
    best_score = -float("inf")
    best_landed = False
    best_frames: list[np.ndarray] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        frames: list[np.ndarray] = []
        step_idx = 0

        if record_gif:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            step_idx += 1

            if record_gif and (step_idx % 2 == 0 or done):
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

        m = info["custom_metrics"]
        score = float(m["native_reward"])
        fuel = float(m["fuel_used"])
        steps = int(m["steps"])
        landed = bool(m["landed_safely"])
        crashed = bool(m["crashed"])
        outcome = "SAFE LANDING" if landed else ("CRASH" if crashed else "TIMEOUT")

        print(f"{ep + 1:>3} | {score:>12.1f} | {fuel:>9.1f} | {steps:>5} | {outcome}")
        scores.append(score)
        fuels.append(fuel)
        successes.append(landed)

        if record_gif and frames:
            is_better = (landed and not best_landed) or (
                landed == best_landed and score > best_score
            )
            if is_better:
                best_landed = landed
                best_score = score
                best_frames = frames + [frames[-1]] * 12

    env.close()

    avg_score = float(np.mean(scores))
    avg_fuel = float(np.mean(fuels))
    success_count = sum(successes)
    print("-" * 58)
    print(f"Average Score : {avg_score:.1f}  (200+ = solved / great landing)")
    print(f"Success Rate  : {success_count}/{episodes} ({success_count / episodes * 100:.0f}%)")
    print(f"Average Fuel  : {avg_fuel:.1f} weighted units")

    if record_gif and best_frames:
        imageio.mimsave(record_gif, best_frames, fps=25, loop=0)
        size_kb = os.path.getsize(record_gif) / 1024.0
        print(f"Saved GIF to '{record_gif}' ({len(best_frames)} frames, {size_kb:.0f} KB).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play back a trained PPO LunarLander-v3 agent."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="lunar_lander_ppo",
        help="Path prefix of the saved PPO model (default: lunar_lander_ppo).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes to run (default: 5).",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable the live Pygame window (useful for headless testing).",
    )
    parser.add_argument(
        "--record-gif",
        type=str,
        default=None,
        help="Optional output path to record the best landing as a GIF.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of argmax for faster, higher-scoring duty-cycle landings.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    play(
        model_path=args.model_path,
        episodes=args.episodes,
        render=not args.no_render,
        record_gif=args.record_gif,
        deterministic=not args.stochastic,
    )


if __name__ == "__main__":
    main()
