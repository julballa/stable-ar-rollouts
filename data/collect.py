"""Collect trajectory data via deterministic checkpoint rollouts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import tyro
from gymnasium import spaces

import envs as _envs  # noqa: F401  registers FluidFrame
from eval import load_policy_fn


@dataclass
class Args:
    checkpoint: str
    """Path to ``agent.pt`` (or its containing run directory)."""

    output_dir: str = ""
    """Default: ``data/datasets/<run_name>``."""

    num_episodes: int = 500
    max_episode_steps: int | None = None
    """Override env default. None = use whatever the env was registered with."""

    seed: int = 1
    val_frac: float = 0.1
    test_frac: float = 0.1

    cuda: bool = True

    policy_noise_std: float = 0.0
    """Gaussian noise std added to actions before env clipping. 0.0 = deterministic."""

    plot_trajectories: bool = True
    """FluidFrame: save ``trajectories.png`` ensemble plot."""

    plot_max_trajectories: int = 24
    """Max paths in ensemble plot (last episode always bold)."""


def _normalize_obs(obs: np.ndarray, obs_rms, eps: float = 1e-8) -> np.ndarray:
    """Match PPO's eval-time wrapper: (o-mean)/sqrt(var+eps), clipped to [-10, 10]."""
    x = np.asarray(obs, dtype=np.float64)
    x = (x - obs_rms.mean) / np.sqrt(obs_rms.var + eps)
    return np.clip(x, -10.0, 10.0).astype(np.float32)


def _apply_env_config_from_checkpoint(checkpoint_path: str) -> dict:
    """Load env_config.json sidecar; caller env vars win."""
    cp = Path(os.path.abspath(os.path.expanduser(checkpoint_path)))
    candidates = [cp.parent / "env_config.json"]
    if cp.is_dir():
        candidates.insert(0, cp / "env_config.json")
    for p in candidates:
        if p.is_file():
            try:
                cfg = json.loads(p.read_text())
            except Exception:
                return {}
            env_vars = cfg.get("env_vars", {})
            for k, v in env_vars.items():
                os.environ.setdefault(str(k), str(v))
            return cfg
    return {}


def _make_collection_env(env_id: str, max_episode_steps: int | None) -> gym.Env:
    """Raw obs, no reward normalization."""
    kwargs = _envs.gym_make_kwargs(env_id)
    if max_episode_steps is not None:
        kwargs["max_episode_steps"] = max_episode_steps
    env = gym.make(env_id, **kwargs)
    env = gym.wrappers.FlattenObservation(env)
    if isinstance(env.action_space, spaces.Box):
        env = gym.wrappers.ClipAction(env)
    return env


def _run_name_from_checkpoint(checkpoint_path: str) -> str | None:
    """Parent directory name of the checkpoint file."""
    cp = Path(os.path.abspath(os.path.expanduser(checkpoint_path.rstrip("/\\"))))
    run_dir = cp.parent if cp.suffix in (".pt", ".pth") else cp
    name = run_dir.name
    if not name or name in (".", "runs", "datasets"):
        return None
    return name


def _auto_output_dir(env_id: str, algo: str, num_episodes: int, run_name: str | None = None) -> str:
    if run_name:
        return f"data/datasets/{run_name}"
    safe_env = env_id.replace("/", "_")
    return f"data/datasets/{safe_env}__{algo}__{num_episodes}ep"


def _split_episode_ids(num_episodes: int, val_frac: float, test_frac: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ids = np.arange(num_episodes)
    rng.shuffle(ids)
    n_val = int(round(num_episodes * val_frac))
    n_test = int(round(num_episodes * test_frac))
    n_train = num_episodes - n_val - n_test
    return {
        "train": sorted(ids[:n_train].tolist()),
        "val": sorted(ids[n_train:n_train + n_val].tolist()),
        "test": sorted(ids[n_train + n_val:].tolist()),
    }


def _downsample_path(xs, ys, max_points: int = 600):
    """Thin path to ``max_points``; keeps first and last."""
    x = np.asarray(xs, dtype=float).reshape(-1)
    y = np.asarray(ys, dtype=float).reshape(-1)
    n = x.size
    if n <= max_points:
        return x, y
    idx = list(range(0, n, max(1, n // max_points)))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    idx = np.asarray(idx)
    return x[idx], y[idx]


def _save_trajectory_plot(unwrapped, traj_paths, out_path: Path, max_paths: int) -> None:
    """Best-effort ``trajectories.png`` via the env's ensemble renderer."""
    try:
        paths = list(traj_paths)
        if max_paths and len(paths) > max_paths:
            sel = np.linspace(0, len(paths) - 1, max_paths).round().astype(int)
            sel = sorted(set(int(i) for i in sel))
            if sel[-1] != len(paths) - 1:
                sel[-1] = len(paths) - 1
            paths = [paths[i] for i in sel]
        naive = unwrapped._naive_ensemble() if hasattr(unwrapped, "_naive_ensemble") else None
        rgb = unwrapped._render_ensemble_rgb(paths, naive)
        if rgb is None:
            print("  (trajectory plot: nothing renderable, skipped)")
            return
        from matplotlib import image as mpimg

        dest = out_path / "trajectories.png"
        mpimg.imsave(str(dest), np.asarray(rgb))
        n_naive = len(naive) if naive else 0
        print(f"  wrote trajectory ensemble plot -> {dest}  ({len(paths)} trained, {n_naive} naïve)")
    except Exception as e:  # noqa: BLE001 — viz must never break collection
        print(f"  (skipped trajectory plot: {type(e).__name__}: {e})")


def main() -> None:
    args = tyro.cli(Args)

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    info = load_policy_fn(args.checkpoint, device=device)
    env_id = info["env_id"]
    algo = info["algo"]
    policy_fn = info["policy_fn"]
    obs_rms = info["obs_rms"]
    action_space = info["action_space"]
    is_box = isinstance(action_space, spaces.Box)

    run_name = _run_name_from_checkpoint(args.checkpoint)
    output_dir = args.output_dir.strip() or _auto_output_dir(env_id, algo, args.num_episodes, run_name)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    env_config = _apply_env_config_from_checkpoint(args.checkpoint)
    env = _make_collection_env(env_id, args.max_episode_steps)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(action_space.shape)) if is_box else 1

    viz_capable = bool(args.plot_trajectories) and hasattr(env.unwrapped, "_render_ensemble_rgb")
    traj_paths: list[tuple[np.ndarray, np.ndarray]] = []

    rng = np.random.default_rng(args.seed)

    metadata = {
        "env_id": env_id,
        "algo": algo,
        "checkpoint": os.path.abspath(os.path.expanduser(args.checkpoint)),
        "num_episodes": args.num_episodes,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "policy_noise_std": args.policy_noise_std,
        "max_episode_steps": args.max_episode_steps,
        "env_config": env_config,
        "seed": args.seed,
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2))

    splits = _split_episode_ids(args.num_episodes, args.val_frac, args.test_frac, args.seed)
    (out_path / "splits.json").write_text(json.dumps(splits, indent=2))

    print(f"collecting {args.num_episodes} eps from {env_id} via {algo} -> {output_dir}")
    print(
        f"  obs_dim={obs_dim} act_dim={act_dim}  "
        f"splits=train:{len(splits['train'])} val:{len(splits['val'])} test:{len(splits['test'])}"
    )

    returns: list[float] = []
    lengths: list[int] = []
    log_every = max(1, args.num_episodes // 20)
    try:
        for ep in range(args.num_episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            obs_list = [np.asarray(obs, dtype=np.float32).copy()]
            act_list: list[np.ndarray] = []
            rew_list: list[float] = []
            term_list: list[bool] = []
            trunc_list: list[bool] = []

            done = False
            while not done:
                policy_in = _normalize_obs(obs, obs_rms) if obs_rms is not None else np.asarray(obs, dtype=np.float32)
                action = policy_fn(policy_in)

                if is_box:
                    action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
                    if args.policy_noise_std > 0.0:
                        action_arr = action_arr + rng.normal(0.0, args.policy_noise_std, size=action_arr.shape).astype(np.float32)
                    step_action = action_arr
                    saved_action = action_arr
                else:
                    step_action = int(action)
                    saved_action = np.asarray([step_action], dtype=np.float32)

                next_obs, reward, terminated, truncated, _ = env.step(step_action)

                act_list.append(saved_action.copy())
                rew_list.append(float(reward))
                term_list.append(bool(terminated))
                trunc_list.append(bool(truncated))
                obs_list.append(np.asarray(next_obs, dtype=np.float32).copy())

                obs = next_obs
                done = bool(terminated or truncated)

            np.savez_compressed(
                out_path / f"episode_{ep:05d}.npz",
                obs=np.stack(obs_list, axis=0).astype(np.float32),
                actions=np.stack(act_list, axis=0).astype(np.float32),
                rewards=np.asarray(rew_list, dtype=np.float32),
                terminated=np.asarray(term_list, dtype=np.bool_),
                truncated=np.asarray(trunc_list, dtype=np.bool_),
                episode_id=np.int64(ep),
            )

            ep_return = float(np.sum(rew_list))
            returns.append(ep_return)
            lengths.append(len(rew_list))

            if viz_capable:
                tx = getattr(env.unwrapped, "_traj_x", None)
                ty = getattr(env.unwrapped, "_traj_y", None)
                if tx and ty and len(tx) >= 2:
                    traj_paths.append(_downsample_path(tx, ty))

            if (ep + 1) % log_every == 0 or ep == args.num_episodes - 1:
                print(f"  ep {ep+1}/{args.num_episodes}  return={ep_return:.2f}  len={len(rew_list)}")

        if viz_capable and traj_paths:
            _save_trajectory_plot(env.unwrapped, traj_paths, out_path, args.plot_max_trajectories)
    finally:
        env.close()

    returns_arr = np.asarray(returns, dtype=np.float64)
    lengths_arr = np.asarray(lengths, dtype=np.float64)
    summary = {
        **metadata,
        "return_mean": float(returns_arr.mean()),
        "return_std": float(returns_arr.std()),
        "length_mean": float(lengths_arr.mean()),
        "length_std": float(lengths_arr.std()),
        "total_transitions": int(lengths_arr.sum()),
    }
    (out_path / "metadata.json").write_text(json.dumps(summary, indent=2))
    print(
        f"done. return={summary['return_mean']:.2f}±{summary['return_std']:.2f} "
        f"over {args.num_episodes} eps ({summary['total_transitions']} transitions)"
    )


if __name__ == "__main__":
    main()
