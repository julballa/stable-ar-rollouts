"""Gym env: action = next-obs prediction, reward = -MSE. Config via ``STATE_PREDICTION_*`` env vars."""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from state_prediction.dataset import _episode_path, _load_split


# Large bound for SAC/DDPG action_scale.
_BOUND_HALFWIDTH = 1e6


class StatePredictionEnv(gym.Env):
    metadata = {"render_modes": []}

    # One process logs predict/ar_mse_per_step (vectorized PPO).
    _metric_logger_claimed = False

    def __init__(
        self,
        dataset_dir: str | None = None,
        frame_stack: int | None = None,
        episode_length: int | None = None,
        split: str | None = None,
        clip_actions: bool | None = None,
        action_conditioning: bool | None = None,
        rollout_horizon: int | None = None,
        start_cutoff: int | None = None,
        delta_action: bool | None = None,
        normalize_obs: bool | None = None,
    ):
        super().__init__()

        dataset_dir = dataset_dir or os.environ.get("STATE_PREDICTION_DATASET_DIR")
        if not dataset_dir:
            raise ValueError(
                "StatePredictionEnv: set STATE_PREDICTION_DATASET_DIR or pass "
                "dataset_dir explicitly."
            )
        if frame_stack is None:
            frame_stack = int(os.environ.get("STATE_PREDICTION_FRAME_STACK", 1))
        if episode_length is None:
            episode_length = int(os.environ.get("STATE_PREDICTION_EPISODE_LENGTH", 1000))
        if split is None:
            split = os.environ.get("STATE_PREDICTION_SPLIT", "train")
        if clip_actions is None:
            clip_actions = bool(int(os.environ.get("STATE_PREDICTION_CLIP_ACTIONS", "1")))
        if action_conditioning is None:
            action_conditioning = bool(int(os.environ.get("STATE_PREDICTION_ACTION_CONDITIONING", "0")))
        if rollout_horizon is None:
            rollout_horizon = int(os.environ.get("STATE_PREDICTION_HORIZON", 200))
        if start_cutoff is None:
            start_cutoff = int(os.environ.get("STATE_PREDICTION_START_CUTOFF", 0))
        if start_cutoff < 0:
            raise ValueError(f"start_cutoff must be >= 0, got {start_cutoff}")
        if delta_action is None:
            delta_action = bool(int(os.environ.get("STATE_PREDICTION_DELTA_ACTION", "1")))
        if normalize_obs is None:
            normalize_obs = bool(int(os.environ.get("STATE_PREDICTION_NORMALIZE_OBS", "0")))

        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.frame_stack = int(frame_stack)
        self.episode_length = int(episode_length)
        self.split = str(split)
        self.start_cutoff = int(start_cutoff)

        # Eval uses rollout_horizon instead of episode_length.
        self._is_eval = bool(int(os.environ.get("STATE_PREDICTION_EVAL", "0")))
        if self._is_eval and rollout_horizon > 0:
            self.episode_length = int(rollout_horizon)

        meta = json.loads((self.dataset_dir / "metadata.json").read_text())
        self.obs_dim = int(meta["obs_dim"])
        self.source_env_id = meta.get("env_id")  # for obs-dim axis labels in viz
        self.act_dim = int(meta.get("act_dim", 0)) if action_conditioning else 0
        self.action_conditioning = bool(action_conditioning)
        self.delta_action = bool(delta_action)

        episode_ids = _load_split(self.dataset_dir, split)
        self._episodes: list[np.ndarray] = []
        self._episode_actions: list[np.ndarray] = []
        for ep in episode_ids:
            data = np.load(_episode_path(self.dataset_dir, ep))
            obs = data["obs"].astype(np.float32)               # (T+1, obs_dim)
            acts = data["actions"].astype(np.float32)          # (T, act_dim)
            if obs.shape[0] >= self.frame_stack + 1:
                self._episodes.append(obs)
                self._episode_actions.append(acts)
        if not self._episodes:
            raise ValueError(
                f"StatePredictionEnv: no usable episodes in split {split!r} "
                f"of {self.dataset_dir} (need at least frame_stack+1 frames per ep)"
            )

        # Optional per-dim obs normalization from train split.
        self.normalize_obs = bool(normalize_obs)
        self._obs_offset = None
        self._obs_scale = None
        if self.normalize_obs:
            from state_prediction.dataset import obs_norm_stats

            self._obs_offset, self._obs_scale = obs_norm_stats(self.dataset_dir, split="train")
            self._episodes = [
                ((ep - self._obs_offset) / self._obs_scale).astype(np.float32)
                for ep in self._episodes
            ]

        def _widen(lo: np.ndarray, hi: np.ndarray) -> None:
            # Ensure hi > lo per dim (no zero-width bounds), in place.
            same = hi <= lo
            if same.any():
                hi[same] = hi[same] + 1e-6
                lo[same] = lo[same] - 1e-6

        if clip_actions:
            stacked = np.concatenate(self._episodes, axis=0)
            obs_lo = stacked.min(axis=0).astype(np.float32)
            obs_hi = stacked.max(axis=0).astype(np.float32)
            _widen(obs_lo, obs_hi)

            if self.delta_action:
                deltas = np.concatenate(
                    [ep[1:] - ep[:-1] for ep in self._episodes], axis=0
                )                                                       # (N_total-n_ep, obs_dim)
                low = deltas.min(axis=0).astype(np.float32)
                high = deltas.max(axis=0).astype(np.float32)
            else:
                low = obs_lo.copy()
                high = obs_hi.copy()
            _widen(low, high)
        else:
            low = np.full(self.obs_dim, -_BOUND_HALFWIDTH, dtype=np.float32)
            high = np.full(self.obs_dim, _BOUND_HALFWIDTH, dtype=np.float32)
            obs_lo = low.copy()
            obs_hi = high.copy()

        self.clip_actions = bool(clip_actions)
        self.action_space = spaces.Box(low=low, high=high, shape=(self.obs_dim,), dtype=np.float32)

        # Obs = stacked window (+ source action if conditioning).
        obs_low = np.tile(obs_lo, self.frame_stack)
        obs_high = np.tile(obs_hi, self.frame_stack)
        if self.act_dim > 0:
            obs_low = np.concatenate([obs_low, np.full(self.act_dim, -_BOUND_HALFWIDTH, dtype=np.float32)])
            obs_high = np.concatenate([obs_high, np.full(self.act_dim, _BOUND_HALFWIDTH, dtype=np.float32)])
        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            shape=(self.frame_stack * self.obs_dim + self.act_dim,),
            dtype=np.float32,
        )

        # Log env config to wandb (skip eval env).
        try:
            import wandb  # type: ignore
            if wandb.run is not None and not self._is_eval:
                wandb.config.update(
                    {
                        "state_prediction/dataset_dir": str(self.dataset_dir),
                        "state_prediction/frame_stack": self.frame_stack,
                        "state_prediction/episode_length": self.episode_length,
                        "state_prediction/split": self.split,
                        "state_prediction/clip_actions": self.clip_actions,
                        "state_prediction/action_conditioning": self.action_conditioning,
                        "state_prediction/start_cutoff": self.start_cutoff,
                        "state_prediction/delta_action": self.delta_action,
                        "state_prediction/normalize_obs": self.normalize_obs,
                        "state_prediction/rollout_horizon": int(rollout_horizon),
                        "state_prediction/act_dim": self.act_dim,
                        "state_prediction/action_low": low.tolist(),
                        "state_prediction/action_high": high.tolist(),
                        "state_prediction/training_mode": os.environ.get(
                            "STATE_PREDICTION_TRAINING_MODE", "rl"
                        ),
                        "predict/method": "rl",
                        "predict/horizon": int(rollout_horizon),
                        "predict/dataset": self.dataset_dir.name,
                    },
                    allow_val_change=True,
                )
        except ImportError:
            pass

        self._episode_obs: np.ndarray | None = None
        self._current_actions: np.ndarray | None = None  # actions for the picked episode
        self._start = 0
        self._t = 0
        self._window: np.ndarray | None = None

        self._viz_every = int(os.environ.get("STATE_PREDICTION_VIZ_EVERY", 100))
        self._rollout_horizon = int(rollout_horizon)
        self._episode_count = 0
        self._viz_actions: list[np.ndarray] = []
        self._viz_true_next: list[np.ndarray] = []

        self._is_metric_logger = not StatePredictionEnv._metric_logger_claimed
        StatePredictionEnv._metric_logger_claimed = True
        self._best_ar_mse_per_step = float("inf")
        self._ep_mse_sum = 0.0
        self._ep_steps = 0

        # AR curve (eval env only); keys match supervised trainer.
        self._ar_curve_window: deque = deque(
            maxlen=int(os.environ.get("STATE_PREDICTION_AR_CURVE_EPISODES", 50))
        )
        self._ar_curve_logged = False

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        needed = self.frame_stack + self.episode_length
        for _ in range(16):
            ep_idx = int(self.np_random.integers(len(self._episodes)))
            self._episode_obs = self._episodes[ep_idx]
            self._current_actions = self._episode_actions[ep_idx]
            if self._episode_obs.shape[0] >= self.start_cutoff + needed:
                break
        T_plus_1 = self._episode_obs.shape[0]
        max_start = max(0, T_plus_1 - needed)
        min_start = min(self.start_cutoff, max_start)
        self._start = int(self.np_random.integers(min_start, max_start + 1))
        self._t = 0
        self._window = self._episode_obs[
            self._start : self._start + self.frame_stack
        ].flatten().astype(np.float32).copy()
        self._viz_actions = []
        self._viz_true_next = []
        self._ep_mse_sum = 0.0
        self._ep_steps = 0
        return self._compose_obs(), {}

    def _compose_obs(self) -> np.ndarray:
        """Observation = stacked window (+ source action if conditioning)."""
        assert self._window is not None
        if self.act_dim == 0:
            return self._window.copy()
        act_idx = self._start + self.frame_stack + self._t - 1
        assert self._current_actions is not None
        n_actions = self._current_actions.shape[0]
        if 0 <= act_idx < n_actions:
            act = self._current_actions[act_idx]
        else:
            act = np.zeros(self.act_dim, dtype=np.float32)
        return np.concatenate([self._window, act.astype(np.float32)], axis=0)

    def step(self, action):
        assert self._episode_obs is not None and self._window is not None, "call reset() first"
        a = np.asarray(action, dtype=np.float32).reshape(-1)[: self.obs_dim]

        gt_idx = self._start + self.frame_stack + self._t
        T_plus_1 = self._episode_obs.shape[0]
        if gt_idx >= T_plus_1:
            return self._compose_obs(), 0.0, False, True, {}
        true_next = self._episode_obs[gt_idx]

        # Delta mode: reconstruct absolute prediction for reward/viz.
        pred_next = (self._window[-self.obs_dim:] + a) if self.delta_action else a

        sqerr = (pred_next - true_next) ** 2
        mse = float(sqerr.mean())
        reward = -mse

        self._ep_mse_sum += mse
        self._ep_steps += 1

        self._viz_actions.append(pred_next.copy())
        self._viz_true_next.append(true_next.copy())

        # AR: shift window with absolute predicted next obs.
        self._window = np.concatenate([self._window[self.obs_dim:], pred_next], axis=0).astype(np.float32)
        self._t += 1

        truncated = self._t >= self.episode_length
        terminated = (self._start + self.frame_stack + self._t) >= T_plus_1
        info = {"mse": mse, "true_next": true_next.copy()}

        if (terminated or truncated):
            self._episode_count += 1
            self._accumulate_ar_curve()
            self._log_comparison_metric()
            if self._viz_every > 0 and self._episode_count % self._viz_every == 0:
                self._maybe_log_rollout_viz()

        return self._compose_obs(), reward, terminated, truncated, info

    def _accumulate_ar_curve(self) -> None:
        """Accumulate per-AR-depth MSE for eval AR curve (eval env only)."""
        if not self._is_eval or not self._viz_actions:
            return
        n = (
            min(len(self._viz_actions), self._rollout_horizon)
            if self._rollout_horizon > 0
            else len(self._viz_actions)
        )
        preds = np.stack(self._viz_actions[:n], axis=0)    # (n, obs_dim)
        truths = np.stack(self._viz_true_next[:n], axis=0) # (n, obs_dim)
        per_depth = ((preds - truths) ** 2).mean(axis=1)   # (n,) MSE at each AR depth
        self._ar_curve_window.append(per_depth)

    def close(self):
        try:
            self._log_ar_curve()
        except Exception:
            pass
        return super().close()

    def _log_ar_curve(self) -> None:
        """Log AR-MSE-vs-horizon curve at eval close (keys match supervised trainer)."""
        if not self._is_eval or self._ar_curve_logged:
            return
        if not self._ar_curve_window:
            return
        try:
            import wandb  # type: ignore
        except ImportError:
            return
        if wandb.run is None:
            return

        # Pad variable-length episodes; nanmean per AR depth.
        L = max(len(a) for a in self._ar_curve_window)
        mat = np.full((len(self._ar_curve_window), L), np.nan, dtype=np.float64)
        for i, a in enumerate(self._ar_curve_window):
            mat[i, : len(a)] = a
        mean_per_depth = np.nanmean(mat, axis=0)           # depth d -> horizon d+1

        self._ar_curve_logged = True
        wandb.define_metric("ar_curve/horizon")
        wandb.define_metric("ar_curve/mse", step_metric="ar_curve/horizon")
        base = int(wandb.run.step) + 1
        i = 0
        for depth in range(L):
            mse = mean_per_depth[depth]
            if not np.isfinite(mse):
                continue
            wandb.log(
                {"ar_curve/horizon": int(depth + 1), "ar_curve/mse": float(mse)},
                step=base + i,
            )
            i += 1

    def _log_comparison_metric(self) -> None:
        """Log ``predict/ar_mse_per_step`` for supervised-vs-RL comparison."""
        if not self._is_metric_logger or self._ep_steps == 0:
            return
        try:
            import wandb  # type: ignore
        except ImportError:
            return
        if wandb.run is None:
            return
        ar_mse = self._ep_mse_sum / self._ep_steps
        wandb.log({"predict/ar_mse_per_step": float(ar_mse)}, step=wandb.run.step)
        if ar_mse < self._best_ar_mse_per_step:
            self._best_ar_mse_per_step = float(ar_mse)
            wandb.run.summary["predict/best_ar_mse_per_step"] = self._best_ar_mse_per_step

    def _gamma_horizon_vline(self):
        """Vertical line at discount horizon 1/(1-γ) from wandb config, or None."""
        try:
            import wandb  # type: ignore
            if wandb.run is None:
                return None, None
            g = wandb.run.config.get("gamma")
            if g is None:
                return None, None
            g = float(g)
            if not (0.0 < g < 1.0):
                return None, None
            h_eff = 1.0 / (1.0 - g)
            return h_eff, f"E[terminal]≈{h_eff:.0f} (γ={g:g})"
        except Exception:
            return None, None

    def _maybe_log_rollout_viz(self) -> None:
        """Log per-dim true-vs-predicted panel (matches supervised trainer)."""
        if not self._viz_actions:
            return
        try:
            import wandb  # type: ignore
        except ImportError:
            return
        if wandb.run is None:
            return

        try:
            import matplotlib.pyplot as plt
            from state_prediction.viz import (
                obs_labels_for_env, plot_error_panel, plot_rollout_panel,
            )
        except ImportError:
            return

        n = min(len(self._viz_actions), self._rollout_horizon) if self._rollout_horizon > 0 else len(self._viz_actions)
        preds = np.stack(self._viz_actions[:n], axis=0)    # (n, obs_dim): predicted next obs
        truths = np.stack(self._viz_true_next[:n], axis=0) # (n, obs_dim): ground-truth next obs
        vline, vline_label = self._gamma_horizon_vline()
        labels = obs_labels_for_env(self.source_env_id, self.obs_dim)
        fig = plot_rollout_panel(
            truths, preds,
            title=f"RL episode {self._episode_count} — true vs predicted (AR rollout)",
            labels=labels,
            vline=vline, vline_label=vline_label,
        )
        err_fig = plot_error_panel(
            truths, preds,
            title=f"RL episode {self._episode_count} — |error| per dim (AR rollout)",
            labels=labels,
        )
        try:
            caption = f"RL · episode {self._episode_count}"
            wandb.log({
                "predict/true_vs_predicted": wandb.Image(fig, caption=caption),
                "predict/error_per_dim": wandb.Image(err_fig, caption=caption),
            })
        finally:
            plt.close(fig)
            plt.close(err_fig)

    def _obs_norm_fn(self, obs_rms):
        """PPO obs_rms normalization fn, or identity."""
        def _norm(o: np.ndarray) -> np.ndarray:
            if obs_rms is None:
                return o
            mean = np.asarray(obs_rms.mean, dtype=np.float32)
            var = np.asarray(obs_rms.var, dtype=np.float32)
            return np.clip((o - mean) / np.sqrt(var + 1e-8), -10.0, 10.0).astype(np.float32)
        return _norm

    def _rollout_row(self, obs, acts, c, max_steps, H, policy_fn, norm_fn,
                     low, high, teacher_force) -> np.ndarray:
        """One deterministic AR rollout; returns length-``H`` per-step MSE row."""
        fs = self.frame_stack
        row = np.full(H, np.nan, dtype=np.float64)
        window = obs[c : c + fs].flatten().astype(np.float32).copy()
        for t in range(max_steps):
            if self.act_dim > 0:
                act_idx = c + fs + t - 1
                a_src = (acts[act_idx] if 0 <= act_idx < acts.shape[0]
                         else np.zeros(self.act_dim, dtype=np.float32))
                obs_in = np.concatenate([window, a_src.astype(np.float32)])
            else:
                obs_in = window.copy()
            a = np.asarray(policy_fn(norm_fn(obs_in)), dtype=np.float32).reshape(-1)[: self.obs_dim]
            a = np.clip(a, low, high)
            pred_next = (window[-self.obs_dim:] + a) if self.delta_action else a
            true_next = obs[c + fs + t]
            row[t] = float(((pred_next - true_next) ** 2).mean())
            shift_in = true_next if teacher_force else pred_next
            window = np.concatenate(
                [window[self.obs_dim:], np.asarray(shift_in, dtype=np.float32)]
            ).astype(np.float32)
        return row

    def all_episodes_ar_mse(
        self, policy_fn, obs_rms=None, teacher_force: bool = False,
    ) -> np.ndarray:
        """Roll every episode once from ``start_cutoff``; returns ``(n_episodes, H)``."""
        fs = self.frame_stack
        H = self._rollout_horizon if self._rollout_horizon > 0 else self.episode_length
        low, high = self.action_space.low, self.action_space.high
        norm_fn = self._obs_norm_fn(obs_rms)

        rows = []
        n_skipped = 0
        for obs, acts in zip(self._episodes, self._episode_actions):
            T = obs.shape[0]
            c = self.start_cutoff
            max_steps = min(H, T - fs - c)
            if max_steps <= 0:
                n_skipped += 1
                continue
            rows.append(self._rollout_row(obs, acts, c, max_steps, H, policy_fn,
                                          norm_fn, low, high, teacher_force))
        if not rows:
            raise ValueError(
                f"all_episodes_ar_mse: every episode is too short for start_cutoff="
                f"{self.start_cutoff} + frame_stack={fs} + 1 step; lower --start-cutoff."
            )
        if n_skipped:
            print(f"all_episodes_ar_mse: skipped {n_skipped} episode(s) shorter than "
                  f"start_cutoff={self.start_cutoff}+fs+1")
        return np.stack(rows, axis=0)

    def sample_ar_mse(
        self, policy_fn, obs_rms=None, n_rollouts: int = 64, seed: int = 0,
        teacher_force: bool = False,
    ) -> np.ndarray:
        """Sample ``n_rollouts`` AR rollouts; returns ``(n_rollouts, H)`` MSE matrix."""
        rng = np.random.default_rng(seed)
        fs = self.frame_stack
        H = self._rollout_horizon if self._rollout_horizon > 0 else self.episode_length
        low, high = self.action_space.low, self.action_space.high
        norm_fn = self._obs_norm_fn(obs_rms)

        usable = [i for i, ep in enumerate(self._episodes) if ep.shape[0] >= fs + 1]
        if not usable:
            raise ValueError("sample_ar_mse: no episode long enough for a rollout")

        out = np.full((n_rollouts, H), np.nan, dtype=np.float64)
        for r in range(n_rollouts):
            ep_idx = int(usable[rng.integers(len(usable))])
            obs = self._episodes[ep_idx]
            acts = self._episode_actions[ep_idx]
            T = obs.shape[0]
            max_steps = min(H, T - fs)
            latest_start = T - fs - max_steps
            min_start = min(self.start_cutoff, latest_start)
            c = int(rng.integers(min_start, latest_start + 1)) if latest_start >= min_start else min_start
            out[r] = self._rollout_row(obs, acts, c, max_steps, H, policy_fn,
                                       norm_fn, low, high, teacher_force)
        return out

    def log_reference_rollout(
        self, policy_fn, obs_rms=None, n_episodes: int = 4,
        teacher_force: bool = False,
    ) -> None:
        """Deterministic val-split reference rollout panels (matches supervised eval)."""
        try:
            import wandb  # type: ignore
        except ImportError:
            return
        if wandb.run is None:
            return
        try:
            import matplotlib.pyplot as plt
            from state_prediction.viz import (
                jitter_metric, obs_labels_for_env, plot_error_panel,
                plot_rollout_panel, sanitize_key,
            )
        except ImportError:
            return

        fs = self.frame_stack
        low, high = self.action_space.low, self.action_space.high
        vline, vline_label = self._gamma_horizon_vline()
        labels = obs_labels_for_env(self.source_env_id, self.obs_dim)
        mode = "teacher-forced" if teacher_force else "AR rollout"
        suffix = "_teacher_forced" if teacher_force else ""
        traj_key = f"predict/true_vs_predicted{suffix}"
        err_key = f"predict/error_per_dim{suffix}"
        jitter_key = f"predict/jitter{suffix}"
        jitter_per_dim_eps: list[np.ndarray] = []

        def _norm(o: np.ndarray) -> np.ndarray:
            if obs_rms is None:
                return o
            mean = np.asarray(obs_rms.mean, dtype=np.float32)
            var = np.asarray(obs_rms.var, dtype=np.float32)
            return np.clip((o - mean) / np.sqrt(var + 1e-8), -10.0, 10.0).astype(np.float32)

        images = []
        err_images = []
        for ep in range(min(n_episodes, len(self._episodes))):
            obs = self._episodes[ep]
            acts = self._episode_actions[ep]
            c = min(self.start_cutoff, max(0, obs.shape[0] - fs - 1))
            steps = obs.shape[0] - fs - c
            if self._rollout_horizon > 0:
                steps = min(steps, self._rollout_horizon)
            if steps <= 0:
                continue
            window = obs[c : c + fs].flatten().astype(np.float32).copy()
            preds, truths = [], []
            for t in range(steps):
                if self.act_dim > 0:
                    act_idx = c + fs + t - 1
                    a_src = (acts[act_idx] if 0 <= act_idx < acts.shape[0]
                             else np.zeros(self.act_dim, dtype=np.float32))
                    obs_in = np.concatenate([window, a_src.astype(np.float32)])
                else:
                    obs_in = window.copy()
                a = np.asarray(policy_fn(_norm(obs_in)), dtype=np.float32).reshape(-1)[: self.obs_dim]
                a = np.clip(a, low, high)  # low/high are delta bounds in delta mode
                pred_next = (window[-self.obs_dim:] + a) if self.delta_action else a
                preds.append(pred_next.copy())
                true_next = obs[c + fs + t]
                truths.append(true_next.copy())
                shift_in = true_next if teacher_force else pred_next
                window = np.concatenate(
                    [window[self.obs_dim:], np.asarray(shift_in, dtype=np.float32)]
                ).astype(np.float32)
            fig = plot_rollout_panel(
                np.stack(truths), np.stack(preds),
                title=f"RL deterministic eval — val episode {ep} ({mode})",
                labels=labels, vline=vline, vline_label=vline_label,
            )
            images.append(wandb.Image(fig, caption=f"RL deterministic eval · {mode} · val episode {ep}"))
            plt.close(fig)
            err_fig = plot_error_panel(
                np.stack(truths), np.stack(preds),
                title=f"RL deterministic eval — val episode {ep} |error| per dim ({mode})",
                labels=labels,
            )
            err_images.append(
                wandb.Image(err_fig, caption=f"RL deterministic eval · {mode} · val episode {ep}")
            )
            plt.close(err_fig)
            _, jit_per_dim = jitter_metric(np.stack(truths), np.stack(preds))
            jitter_per_dim_eps.append(jit_per_dim)
        if images:
            if jitter_per_dim_eps:
                per_dim = np.mean(np.stack(jitter_per_dim_eps, axis=0), axis=0)
                wandb.run.summary[jitter_key] = float(per_dim.mean())
                for d in range(self.obs_dim):
                    lab = (labels[d] if labels is not None and d < len(labels)
                           else f"obs[{d}]")
                    wandb.run.summary[f"{jitter_key}/{sanitize_key(lab)}"] = float(per_dim[d])
            wandb.log({traj_key: images, err_key: err_images})
