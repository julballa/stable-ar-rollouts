"""DMPO — distributional MPO with TD(n) critic."""

from __future__ import annotations

from dataclasses import dataclass

import tyro
import wandb

import envs as _envs
from .mpo_common import train


@dataclass
class Args:
    exp_name: str = "dmpo"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    wandb_project: str = "stable-ar-rollouts"
    wandb_entity: str | None = None
    wandb_mode: str = "online"
    wandb_run_id: str | None = None
    capture_video: bool = False
    save_model: bool = True
    save_best: bool = True
    best_window: int = 100
    save_every: int = 0  # if > 0, save runs/<run>/checkpoints/ckpt_step_*.pt every this many env steps
    runs_dir: str = "runs"
    eval_episodes: int = 10

    env_id: str = "dm_control/cartpole-swingup-v0"
    total_timesteps: int = 1_000_000
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    batch_size: int = 256
    learning_starts: int = 1_000
    train_frequency: int = 4
    log_frequency: int = 25

    epsilon_non_parametric: float = 0.1
    epsilon_parametric_mu: float = 0.01
    epsilon_parametric_sigma: float = 1e-6
    epsilon_penalty: float = 0.001
    target_network_update_period: int = 100
    variable_update_period: int = 1000
    action_sampling_number: int = 20
    policy_q_lr: float = 3e-4
    dual_lr: float = 1e-2
    policy_init_scale: float = 0.5
    policy_min_scale: float = 1e-6
    n_step: int = 4

    vmax_values: float = 1600.0
    """Q-value support [-vmax, vmax]; ~150 for dm_control."""
    categorical_num_bins: int = 51


def main():
    args = tyro.cli(Args)
    train(
        args,
        distributional=True,
        algo_name="dmpo",
        _envs_module=_envs,
        wandb_module=wandb,
    )


if __name__ == "__main__":
    main()
