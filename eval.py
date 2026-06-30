"""Eval-only: load a checkpoint and run eval (metrics + video)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import tyro
import wandb

import envs as _envs


def checkpoint_path_for_run(runs_dir: str, run_name: str) -> str:
    """Path to the single checkpoint file for one training run."""
    return os.path.join(runs_dir, run_name, "agent.pt")


@dataclass
class Args:
    checkpoint: str = ""
    """One ``agent.pt`` file, or the ``<run_name>`` directory containing it."""

    runs_dir: str = ""
    """Artifact root (wandb local dir, parent of ``run_name``). Empty = infer from checkpoint path."""

    run_name: str = ""
    """Subfolder under ``runs_dir`` for ``eval_videos/``. Empty = infer from checkpoint parent dir name."""

    eval_episodes: int = 10
    seed: int = 1
    cuda: bool = True
    wandb_mode: str = "online"  # online | offline | disabled
    wandb_project: str = "stable-ar-rollouts"
    wandb_entity: str | None = None
    exp_name_suffix: str = "eval"


class _RMS:
    """Minimal stand-in for gymnasium's RunningMeanStd (exposes .mean, .var)."""

    def __init__(self, mean: np.ndarray, var: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.var = np.asarray(var, dtype=np.float64)


def _spaces_for(env_id: str):
    """Throwaway env to read observation/action spaces."""
    construction_envs = gym.vector.SyncVectorEnv(
        [_envs.make_env(env_id, 0, False, "_eval_load", 0.99, normalize=False)]
    )
    return construction_envs


def _apply_env_config_from_checkpoint(checkpoint_path: str) -> dict:
    """Load env_config.json sidecar and set env vars (caller values win)."""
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
            for k, v in cfg.get("env_vars", {}).items():
                os.environ.setdefault(str(k), str(v))
            return cfg
    return {}


def _resolve_checkpoint_path(checkpoint_path: str) -> str:
    cp = os.path.abspath(os.path.expanduser(checkpoint_path.rstrip("/\\")))
    if os.path.isdir(cp):
        cp = os.path.join(cp, "agent.pt")
    elif not cp.endswith((".pt", ".pth")):
        cp = os.path.join(cp, "agent.pt")
    if not cp.endswith((".pt", ".pth")):
        raise ValueError(f"checkpoint must resolve to a .pt / .pth file: {checkpoint_path!r} → {cp!r}")
    if not os.path.isfile(cp):
        raise FileNotFoundError(f"checkpoint not found: {cp}")
    return cp


def load_policy_fn(
    checkpoint_path: str,
    device: torch.device | None = None,
) -> dict:
    """Load checkpoint; return policy_fn, obs_rms, and metadata."""
    cp = _resolve_checkpoint_path(checkpoint_path)
    ckpt = torch.load(cp, map_location="cpu", weights_only=False)
    algo = ckpt.get("algo")
    saved_args = ckpt.get("args", {}) or {}
    env_id = saved_args.get("env_id")
    if algo not in ("ppo", "sac", "ddpg", "td3", "mpo", "dmpo") or env_id is None:
        raise ValueError(
            f"checkpoint {cp} missing 'rl' / 'args.env_id'. "
            "Retrain with current rl/*.py training scripts."
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    construction_envs = _spaces_for(env_id)
    try:
        single_env = construction_envs.envs[0]
        obs_dim = int(np.prod(single_env.observation_space.shape))
        act_dim = int(np.prod(single_env.action_space.shape)) if hasattr(single_env.action_space, "shape") else 1
        action_space = single_env.action_space
        obs_rms = None

        if algo == "ppo":
            from rl.ppo import Agent as PPOAgent

            agent = PPOAgent(
                construction_envs,
                hidden_dim=int(saved_args.get("hidden_dim", 64)),
                actor_hidden_dim=saved_args.get("actor_hidden_dim"),
                actor_num_hidden_layers=int(saved_args.get("actor_num_hidden_layers", 2)),
                actor_activation=str(saved_args.get("actor_activation", "tanh")),
            ).to(device)
            agent.load_state_dict(ckpt["agent"])
            agent.eval()
            # Warm-started PPO skips obs normalization.
            if "obs_rms_mean" in ckpt:
                obs_rms = _RMS(ckpt["obs_rms_mean"], ckpt["obs_rms_var"])

            def policy_fn(obs_np: np.ndarray):
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
                    if agent.is_continuous:
                        return agent.actor(obs_t).cpu().numpy().squeeze(0)
                    return int(agent.actor(obs_t).argmax(dim=-1).item())
        elif algo == "sac":
            from rl.sac import Actor as SACActor

            ls_min = float(saved_args.get("log_std_min", -5.0))
            ls_max = float(saved_args.get("log_std_max", 2.0))
            actor = SACActor(
                obs_dim, act_dim, action_space,
                log_std_min=ls_min, log_std_max=ls_max,
            ).to(device)
            actor.load_state_dict(ckpt["actor"])
            actor.eval()

            def policy_fn(obs_np: np.ndarray):
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
                    mu, _ = actor(obs_t)
                    mean = torch.tanh(mu) * actor.action_scale + actor.action_bias
                    return mean.cpu().numpy().squeeze(0)
        elif algo in ("ddpg", "td3"):
            if algo == "ddpg":
                from rl.ddpg import Actor as DetActor

                actor_kwargs: dict = {}
            else:
                from rl.td3 import Actor as DetActor

                # Pre-configurable-actor checkpoints fall back to relu/256x2/squash.
                actor_kwargs = dict(
                    hidden_dim=int(saved_args.get("actor_hidden_dim", 256)),
                    num_hidden_layers=int(saved_args.get("actor_num_hidden_layers", 2)),
                    activation=str(saved_args.get("actor_activation", "relu")),
                    squash=bool(saved_args.get("actor_squash", True)),
                )

            actor = DetActor(obs_dim, act_dim, action_space, **actor_kwargs).to(device)
            actor.load_state_dict(ckpt["actor"])
            actor.eval()

            def policy_fn(obs_np: np.ndarray):
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
                    return actor(obs_t).cpu().numpy().squeeze(0)
        else:  # mpo / dmpo
            from rl.mpo_common import Actor as MPOActor, mean_env_action

            pis = float(ckpt.get("policy_init_scale", saved_args.get("policy_init_scale", 0.5)))
            pms = float(ckpt.get("policy_min_scale", saved_args.get("policy_min_scale", 1e-6)))
            actor = MPOActor(obs_dim, act_dim, policy_init_scale=pis, policy_min_scale=pms).to(device)
            actor.load_state_dict(ckpt["actor"])
            actor.eval()

            def policy_fn(obs_np: np.ndarray):
                return mean_env_action(actor, obs_np, device, action_space)
    finally:
        construction_envs.close()

    return {
        "policy_fn": policy_fn,
        "obs_rms": obs_rms,
        "env_id": env_id,
        "algo": algo,
        "saved_args": saved_args,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "action_space": action_space,
    }


def evaluate_checkpoint(
    checkpoint_path: str,
    *,
    eval_episodes: int,
    seed: int,
    runs_dir: str,
    run_name: str | None = None,
    device: torch.device | None = None,
    wandb_log_step: int | None = None,
) -> dict[str, float]:
    """Run eval; optionally log metrics to wandb at ``wandb_log_step``."""
    cp = _resolve_checkpoint_path(checkpoint_path)
    if not run_name or not str(run_name).strip():
        run_name = os.path.basename(os.path.dirname(cp)) or "eval"

    info = load_policy_fn(cp, device=device)
    _apply_env_config_from_checkpoint(cp)
    # Enable StatePrediction AR curve during eval only (not construction env above).
    _prev_eval_flag = os.environ.get("STATE_PREDICTION_EVAL")
    os.environ["STATE_PREDICTION_EVAL"] = "1"
    try:
        metrics = _envs.run_eval(
            env_id=info["env_id"],
            run_name=run_name,
            runs_dir=runs_dir,
            num_episodes=eval_episodes,
            seed=seed,
            policy_fn=info["policy_fn"],
            obs_rms=info["obs_rms"],
        )
    finally:
        if _prev_eval_flag is None:
            os.environ.pop("STATE_PREDICTION_EVAL", None)
        else:
            os.environ["STATE_PREDICTION_EVAL"] = _prev_eval_flag
    if metrics and wandb_log_step is not None:
        # Clamp step past any AR-curve logging during env.close().
        run_step = int(wandb.run.step) if wandb.run is not None else 0
        safe_step = max(int(wandb_log_step), run_step) + 1
        wandb.log(metrics, step=safe_step)
        if wandb.run is not None:
            wandb.run.summary.update(metrics)

    # Deterministic reference rollout panels (matches supervised trainer).
    if info.get("env_id") == "StatePrediction-v0" and wandb.run is not None:
        try:
            from state_prediction.prediction_env import StatePredictionEnv
            ref_env = StatePredictionEnv(split="val")
            ref_env.log_reference_rollout(info["policy_fn"], obs_rms=info.get("obs_rms"))
            print("eval: logged deterministic reference panel -> predict/true_vs_predicted")
            # Teacher-forced panel isolates AR feedback vs mapping error.
            if os.environ.get("STATE_PREDICTION_TEACHER_FORCE_EVAL", "1") != "0":
                ref_env.log_reference_rollout(
                    info["policy_fn"], obs_rms=info.get("obs_rms"), teacher_force=True,
                )
                print("eval: logged teacher-forced reference panel -> "
                      "predict/true_vs_predicted_teacher_forced")
            ref_env.close()
        except Exception as e:
            import traceback
            print(f"eval: deterministic reference panel skipped ({type(e).__name__}: {e})", file=sys.stderr)
            traceback.print_exc()
    return metrics


def main() -> None:
    args = tyro.cli(Args)
    if not args.checkpoint.strip():
        print("error: pass exactly one checkpoint: --checkpoint /path/to/<run_name>/agent.pt", file=sys.stderr)
        sys.exit(1)
    path = os.path.abspath(os.path.expanduser(args.checkpoint.rstrip("/\\")))
    if os.path.isdir(path):
        path = os.path.join(path, "agent.pt")
    elif not path.endswith((".pt", ".pth")):
        path = os.path.join(path, "agent.pt")

    if not os.path.isfile(path):
        print(f"error: checkpoint file not found: {path}", file=sys.stderr)
        sys.exit(1)

    ckpt_dir = os.path.dirname(path)
    inferred_run = os.path.basename(ckpt_dir) or "eval"
    inferred_root = os.path.dirname(ckpt_dir) or "."

    run_name_eval = args.run_name.strip() or inferred_run
    runs_root = args.runs_dir.strip() or inferred_root

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {}) or {}

    wandb_run_name = f"{run_name_eval}__{args.exp_name_suffix}"
    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        config={
            **saved_args,
            "checkpoint": path,
            "eval_episodes": args.eval_episodes,
            "runs_dir": runs_root,
            "run_name": run_name_eval,
        },
        name=wandb_run_name,
        monitor_gym=True,
        save_code=True,
        dir=runs_root,
    )

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    metrics = evaluate_checkpoint(
        path,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        runs_dir=runs_root,
        run_name=run_name_eval,
        device=device,
        wandb_log_step=None,
    )
    if metrics:
        wandb.log(metrics)
        print(
            f"eval: return={metrics['eval/episodic_return_mean']:.2f} "
            f"± {metrics['eval/episodic_return_std']:.2f} "
            f"over {int(metrics['eval/num_episodes'])} eps"
        )
    else:
        print("eval: no episodes completed")
    wandb.finish()


if __name__ == "__main__":
    main()
