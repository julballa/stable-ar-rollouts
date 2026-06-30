"""Rolling best.pt on improving windowed return; agent.pt unchanged."""

from __future__ import annotations

import collections
import os
from typing import Callable

import torch


def record_run_metadata(ckpt_path: str) -> None:
    """Log checkpoint path + StatePrediction/SLURM metadata to wandb summary."""
    try:
        import wandb  # type: ignore
    except ImportError:
        return
    if wandb.run is None:
        return
    try:
        wandb.run.summary["checkpoint_path"] = os.path.abspath(ckpt_path)
        for env_key, sum_key in (
            ("STATE_PREDICTION_DELTA_ACTION", "state_prediction/delta_action"),
            ("STATE_PREDICTION_FRAME_STACK", "state_prediction/frame_stack"),
            ("STATE_PREDICTION_ACTION_CONDITIONING", "state_prediction/action_conditioning"),
        ):
            val = os.environ.get(env_key)
            if val is not None:
                wandb.run.summary[sum_key] = val
        for env_key, sum_key in (
            ("SLURM_JOB_ID", "slurm_job_id"),
            ("SLURM_JOB_NAME", "slurm_job_name"),
        ):
            val = os.environ.get(env_key)
            if val:
                wandb.run.summary[sum_key] = val
    except Exception:
        pass


class PeriodicCheckpointer:
    """Save ``ckpt_step_NNNNNNNNN.pt`` every ``every`` env steps."""

    def __init__(self, ckpt_dir: str, every: int, enabled: bool = True):
        self.ckpt_dir = ckpt_dir
        self.every = int(every)
        self.enabled = bool(enabled) and self.every > 0
        self.next_save_step = self.every
        self.last_saved_step: int | None = None
        self.saved_paths: list[str] = []

    def maybe_save(
        self,
        global_step: int,
        build_ckpt: Callable[[], dict],
    ) -> bool:
        if not self.enabled:
            return False
        if global_step < self.next_save_step:
            return False
        os.makedirs(self.ckpt_dir, exist_ok=True)
        path = os.path.join(self.ckpt_dir, f"ckpt_step_{global_step:09d}.pt")
        ckpt = build_ckpt()
        ckpt["global_step"] = int(global_step)
        torch.save(ckpt, path)
        self.last_saved_step = int(global_step)
        self.saved_paths.append(path)
        self.next_save_step = ((global_step // self.every) + 1) * self.every
        return True


class BestCheckpointer:
    """Save ``best.pt`` when rolling-mean episode return improves."""

    def __init__(
        self,
        ckpt_path: str,
        window: int = 100,
        min_episodes: int = 10,
        enabled: bool = True,
    ):
        self.ckpt_path = ckpt_path
        self.window = int(window)
        self.min_episodes = int(min_episodes)
        self.enabled = bool(enabled)
        self.returns: collections.deque[float] = collections.deque(maxlen=self.window)
        self.best = -float("inf")
        self.last_save_step: int | None = None

    def update(
        self,
        episode_return: float,
        build_ckpt: Callable[[], dict],
        *,
        global_step: int | None = None,
    ) -> bool:
        """Push one episode return. Returns True iff a save occurred."""
        if not self.enabled:
            return False
        self.returns.append(float(episode_return))
        if len(self.returns) < self.min_episodes:
            return False
        mean = sum(self.returns) / len(self.returns)
        if mean <= self.best:
            return False
        self.best = mean
        os.makedirs(os.path.dirname(self.ckpt_path), exist_ok=True)
        ckpt = build_ckpt()
        ckpt["best_return_mean"] = float(mean)
        ckpt["best_return_window"] = self.window
        if global_step is not None:
            ckpt["best_global_step"] = int(global_step)
            self.last_save_step = int(global_step)
        torch.save(ckpt, self.ckpt_path)
        return True
