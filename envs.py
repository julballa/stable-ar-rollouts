"""Env registry and CleanRL-style ``make_env`` factory.

dm_control via shimmy; FluidFrame Taylor-Green; StatePrediction-v0.
FluidFrame: ``FLUIDFRAME_PATH`` or ``scripts/install_fluidframe.sh``.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers.normalize import RunningMeanStd


_FLUIDFRAME_ON_PATH = False


def _ensure_fluidframe_on_path() -> None:
    global _FLUIDFRAME_ON_PATH
    if _FLUIDFRAME_ON_PATH:
        return
    path = os.environ.get("FLUIDFRAME_PATH")
    if not path:
        here = Path(__file__).resolve().parent
        for candidate in (here / "external" / "fluidframe", Path.cwd() / "external" / "fluidframe"):
            if candidate.is_dir():
                path = str(candidate)
                break
    if not path:
        raise ImportError(
            "FluidFrame source not found. Run scripts/install_fluidframe.sh "
            "or set FLUIDFRAME_PATH."
        )
    if path not in sys.path:
        # Append so our eval.py wins over FluidFrame's top-level eval.py.
        sys.path.append(path)
    _FLUIDFRAME_ON_PATH = True


_MIN_FLOW_SPEED_THRESHOLD = 1e-8


def _taylor_green_vorticity_gradient_scaled(x: float, y: float) -> tuple[float, float]:
    """∇(ω/u0) for ω = u0 cos(x) cos(y) at periodic coords x, y ∈ [0, 2π)."""
    return (-np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y))


class FluidFrameTaylorGreenContinuousEnv(gym.Env):
    """FluidFrame Taylor-Green with Box(5,) obs and Box(1,) act (preferred heading).

    Logs swimmer-trajectory wandb plots instead of per-frame video.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        max_episode_steps: int = 10000,
        swimmer_speed: float | None = None,
        flow_speed: float | None = None,
        alignment_timescale: float | None = None,
        dt: float | None = None,
        render_mode: str | None = None,
        render_size: int = 384,
    ):
        """Knobs: kwarg > ``FLUIDFRAME_<NAME>`` env var > upstream default."""
        super().__init__()
        _ensure_fluidframe_on_path()
        from environments.taylor_green_continuous import TaylorGreenContinuousEnvironment

        def _resolve(name: str, kwarg_val: float | None, default: float) -> float:
            if kwarg_val is not None:
                return float(kwarg_val)
            env_val = os.environ.get(f"FLUIDFRAME_{name.upper()}")
            if env_val is not None and env_val != "":
                return float(env_val)
            return float(default)

        swimmer_speed = _resolve("swimmer_speed", swimmer_speed, 0.3)
        flow_speed = _resolve("flow_speed", flow_speed, 1.0)
        alignment_timescale = _resolve("alignment_timescale", alignment_timescale, 1.0)
        dt = _resolve("dt", dt, 0.01)

        self._cls = TaylorGreenContinuousEnvironment
        self._init_kwargs = dict(
            dt=dt,
            swimmer_speed=swimmer_speed,
            flow_speed=flow_speed,
            alignment_timescale=alignment_timescale,
            action_type="continuous",
        )
        self._write_env_config_sidecar()  # best-effort env_config.json for eval/collect
        self._env = None
        self._max_episode_steps = max_episode_steps
        self._step_count = 0

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(5,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-np.pi, high=np.pi, shape=(1,), dtype=np.float32,
        )

        self.render_mode = render_mode
        self.render_size = int(render_size)
        self._last_action: float = 0.0
        self._render_fig = None
        self._render_artists: dict = {}

        self._traj_viz_every = int(os.environ.get("FLUIDFRAME_TRAJ_VIZ_EVERY", "1000") or 0)
        self._episode_count = 0
        self._viz_total_steps = 0
        self._traj_x: list[float] = []
        self._traj_y: list[float] = []
        self._last_traj: tuple[np.ndarray, np.ndarray] | None = None

        # Ensemble plot: last N trained paths + optional naïve swim-up baseline.
        self._ensemble_size = int(os.environ.get("FLUIDFRAME_ENSEMBLE_SIZE", "8") or 8)
        self._ensemble_naive = os.environ.get(
            "FLUIDFRAME_ENSEMBLE_NAIVE", "1"
        ).lower() not in ("0", "false", "no", "")
        _naive_steps_env = os.environ.get("FLUIDFRAME_ENSEMBLE_NAIVE_STEPS")
        self._naive_steps = (
            int(_naive_steps_env) if _naive_steps_env
            else min(self._max_episode_steps, 2000)
        )
        self._traj_buffer: deque = deque(maxlen=max(1, self._ensemble_size))
        self._naive_paths: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._traj_log_enabled = (render_mode == "rgb_array")

    def _write_env_config_sidecar(self) -> None:
        """Write env_config.json next to checkpoint; no-op if wandb inactive."""
        try:
            import wandb  # type: ignore
            import json
            if wandb.run is None:
                return
            run_dir = getattr(wandb.run, "dir", None)
            if not run_dir:
                return
            kwargs = self._init_kwargs
            cfg = {
                "env_id": "FluidFrameTaylorGreenContinuous-v0",
                "values": {
                    "swimmer_speed": kwargs["swimmer_speed"],
                    "flow_speed": kwargs["flow_speed"],
                    "alignment_timescale": kwargs["alignment_timescale"],
                    "dt": kwargs["dt"],
                },
                "env_vars": {
                    "FLUIDFRAME_SWIMMER_SPEED": str(kwargs["swimmer_speed"]),
                    "FLUIDFRAME_FLOW_SPEED": str(kwargs["flow_speed"]),
                    "FLUIDFRAME_ALIGNMENT_TIMESCALE": str(kwargs["alignment_timescale"]),
                    "FLUIDFRAME_DT": str(kwargs["dt"]),
                },
            }
            # wandb.run.dir is .../wandb/run-*/files/; checkpoint lives in runs/<run_name>/.
            runs_root = Path(run_dir).parent.parent.parent
            run_name = getattr(wandb.run, "name", None)
            target_dir = runs_root / run_name if run_name else runs_root
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "env_config.json").write_text(json.dumps(cfg, indent=2))
            except Exception:
                (Path(run_dir) / "env_config.json").write_text(json.dumps(cfg, indent=2))
        except ImportError:
            return

    def _build_observation(self) -> np.ndarray:
        env = self._env
        if abs(env.u0) > _MIN_FLOW_SPEED_THRESHOLD:
            vorticity_scaled = float(env.flow_vorticity / env.u0)
        else:
            vorticity_scaled = 0.0

        vx, vy = env.swimming_velocity
        speed = float(env.swimmer_speed)
        if speed > 0.0:
            cos_orientation = float(vx / speed)
            sin_orientation = float(vy / speed)
        else:
            cos_orientation = sin_orientation = 0.0

        x, y = (np.asarray(env.swimmer_position) % (2 * np.pi)).tolist()
        grad_x, grad_y = _taylor_green_vorticity_gradient_scaled(x, y)
        return np.array(
            [
                vorticity_scaled,
                cos_orientation,
                sin_orientation,
                grad_x,
                grad_y,
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if self._env is None or seed is not None:
            self._env = self._cls(seed=seed, **self._init_kwargs)
        self._env.reset()
        self._step_count = 0
        self._last_action = 0.0
        self._traj_x = []
        self._traj_y = []
        self._record_position()
        return self._build_observation(), {}

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        self._last_action = a
        # FluidFrame expects 2D (cos, sin) preferred heading.
        _, reward = self._env.step(
            np.array([np.cos(a), np.sin(a)], dtype=np.float64)
        )
        self._step_count += 1
        self._record_position()
        self._maybe_log_trajectory_viz()
        truncated = self._step_count >= self._max_episode_steps
        if truncated:
            self._end_episode()
        return self._build_observation(), float(reward), False, truncated, {}

    def render(self):
        if self.render_mode != "rgb_array" or self._env is None:
            return None
        return self._render_frame()

    def _render_frame(self) -> np.ndarray:
        import matplotlib
        matplotlib.use("Agg", force=False)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        if self._render_fig is None:
            size_in = self.render_size / 100.0
            fig = Figure(figsize=(size_in, size_in), dpi=100)
            FigureCanvasAgg(fig)  # binds fig.canvas
            ax = fig.add_subplot(111)

            # Precompute static Taylor-Green vorticity field.
            N = 128
            xs = np.linspace(0.0, 2 * np.pi, N)
            ys = np.linspace(0.0, 2 * np.pi, N)
            X, Y = np.meshgrid(xs, ys, indexing="xy")
            u0 = float(self._env.u0)
            omega = u0 * np.cos(X) * np.cos(Y)
            vmax = float(np.abs(omega).max()) or 1.0

            ax.imshow(
                omega, origin="lower", extent=[0, 2 * np.pi, 0, 2 * np.pi],
                cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal",
            )
            ax.set_xlim(0, 2 * np.pi)
            ax.set_ylim(0, 2 * np.pi)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("Taylor-Green vorticity  (red + / blue −)", fontsize=10)

            (swimmer,) = ax.plot([0], [0], "o", markersize=12,
                                 markerfacecolor="yellow", markeredgecolor="black")
            (orient_line,) = ax.plot([0, 0], [0, 0], "-", color="lime", lw=2.5,
                                     label="orientation")
            (action_line,) = ax.plot([0, 0], [0, 0], "--", color="cyan", lw=1.5,
                                     alpha=0.85, label="preferred (action)")
            ax.legend(loc="upper right", fontsize=8, framealpha=0.7)

            self._render_fig = fig
            self._render_artists = {
                "swimmer": swimmer,
                "orient_line": orient_line,
                "action_line": action_line,
            }

        # Periodic wrap so swimmer stays in the rendered tile.
        x, y = (np.asarray(self._env.swimmer_position) % (2 * np.pi)).tolist()
        theta = float(self._env.orientation)
        a_theta = float(self._last_action)
        arrow_len = 0.5

        self._render_artists["swimmer"].set_data([x], [y])
        self._render_artists["orient_line"].set_data(
            [x, x + arrow_len * np.cos(theta)],
            [y, y + arrow_len * np.sin(theta)],
        )
        self._render_artists["action_line"].set_data(
            [x, x + arrow_len * np.cos(a_theta)],
            [y, y + arrow_len * np.sin(a_theta)],
        )

        self._render_fig.canvas.draw()
        return np.asarray(self._render_fig.canvas.buffer_rgba())[:, :, :3].copy()

    # --- trajectory viz (wandb) ---

    def _record_position(self) -> None:
        if self._env is None:
            return
        pos = np.asarray(self._env.swimmer_position, dtype=float).reshape(-1)
        self._traj_x.append(float(pos[0]))
        self._traj_y.append(float(pos[1]))

    def _end_episode(self) -> None:
        if len(self._traj_x) >= 2:
            self._last_traj = (
                np.asarray(self._traj_x, dtype=float),
                np.asarray(self._traj_y, dtype=float),
            )
            self._traj_buffer.append(self._last_traj)
        self._episode_count += 1

    def _maybe_log_trajectory_viz(self) -> None:
        """Idx-0 worker logs in-progress path every ``_traj_viz_every`` steps."""
        if not self._traj_log_enabled or self._traj_viz_every <= 0:
            return
        self._viz_total_steps += 1
        if self._viz_total_steps % self._traj_viz_every != 0:
            return
        if len(self._traj_x) < 2:
            return
        traj = (
            np.asarray(self._traj_x, dtype=float),
            np.asarray(self._traj_y, dtype=float),
        )
        self._log_trajectory(key="rollout/trajectory", traj=traj)

    def log_last_trajectory(self, key: str = "rollout/trajectory", step: int | None = None) -> None:
        """Log the most recently completed episode (used by ``run_eval``)."""
        self._log_trajectory(key=key, step=step)

    def _log_trajectory(
        self, key: str, step: int | None = None,
        traj: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        trained = list(self._traj_buffer)
        if traj is not None:
            trained.append(traj)
        if not trained and self._last_traj is not None:
            trained = [self._last_traj]
        if not trained:
            return
        try:
            import wandb  # type: ignore
        except ImportError:
            return
        if wandb.run is None:
            return
        try:
            naive = self._naive_ensemble()  # one-time, cached
            rgb = self._render_ensemble_rgb(trained, naive)
        except Exception:
            return
        if rgb is None:
            return
        payload = {key: wandb.Image(rgb)}
        # Pin step to avoid wandb "monotonically increasing" errors with mixed logging.
        if step is None:
            step = getattr(wandb.run, "step", None)
        if step is not None:
            wandb.log(payload, step=int(step))
        else:
            wandb.log(payload)

    def _naive_ensemble(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Cached naïve swim-up baseline rollouts for the ensemble plot."""
        if self._naive_paths is not None:
            return self._naive_paths
        self._naive_paths = []  # cache even if empty
        if not self._ensemble_naive or self._ensemble_size <= 0:
            return self._naive_paths
        try:
            self._naive_paths = self._compute_naive_rollouts(
                n=self._ensemble_size, steps=self._naive_steps,
            )
        except Exception:
            self._naive_paths = []
        return self._naive_paths

    def _compute_naive_rollouts(
        self, n: int, steps: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Roll out always-swim-up policy ``n`` times on fresh env instances."""
        up = np.array([0.0, 1.0], dtype=np.float64)
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(int(n)):
            env = self._cls(seed=70_000 + i, **self._init_kwargs)
            env.reset()
            pos0 = np.asarray(env.swimmer_position, dtype=float).reshape(-1)
            xs = [float(pos0[0])]
            ys = [float(pos0[1])]
            for _ in range(int(steps)):
                env.step(up)
                pos = np.asarray(env.swimmer_position, dtype=float).reshape(-1)
                xs.append(float(pos[0]))
                ys.append(float(pos[1]))
            out.append((np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)))
        return out

    def _render_ensemble_rgb(
        self,
        trained_paths: list[tuple[np.ndarray, np.ndarray]],
        naive_paths: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> np.ndarray | None:
        """Ensemble trajectory figure over Taylor-Green vorticity; HxWx3 uint8."""
        if self._env is None:
            return None
        import matplotlib
        matplotlib.use("Agg", force=False)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.lines import Line2D

        def _clean(paths):
            out = []
            for p in paths or []:
                xs = np.asarray(p[0], dtype=float).reshape(-1)
                ys = np.asarray(p[1], dtype=float).reshape(-1)
                if xs.size >= 2 and xs.size == ys.size:
                    out.append((xs, ys))
            return out

        trained = _clean(trained_paths)
        naive = _clean(naive_paths)
        if not trained and not naive:
            return None

        # Bounding box over every overlaid path.
        all_x = np.concatenate([p[0] for p in trained + naive])
        all_y = np.concatenate([p[1] for p in trained + naive])
        pad = 0.5
        xmin, xmax = float(all_x.min()) - pad, float(all_x.max()) + pad
        ymin, ymax = float(all_y.min()) - pad, float(all_y.max()) + pad
        # At least one 2π cell so flow structure stays visible for short paths.
        if xmax - xmin < 2 * np.pi:
            cx = 0.5 * (xmin + xmax)
            xmin, xmax = cx - np.pi, cx + np.pi
        if ymax - ymin < 2 * np.pi:
            cy = 0.5 * (ymin + ymax)
            ymin, ymax = cy - np.pi, cy + np.pi

        w = xmax - xmin
        h = ymax - ymin
        base = self.render_size / 100.0
        ar = float(np.clip(h / max(w, 1e-9), 0.5, 6.0))
        fig = Figure(figsize=(base, base * ar), dpi=100)
        FigureCanvasAgg(fig)  # binds fig.canvas
        ax = fig.add_subplot(111)

        # Static vorticity field, faint so trajectories pop.
        N = 200
        gx = np.linspace(xmin, xmax, N)
        gy = np.linspace(ymin, ymax, N)
        X, Y = np.meshgrid(gx, gy, indexing="xy")
        u0 = float(self._env.u0)
        omega = u0 * np.cos(X) * np.cos(Y)
        vmax = float(np.abs(omega).max()) or 1.0
        im = ax.imshow(
            omega, origin="lower", extent=[xmin, xmax, ymin, ymax],
            cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal",
            interpolation="bilinear", alpha=0.32,
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("vorticity", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        if cbar.solids is not None:
            cbar.solids.set(alpha=1.0)

        purple = "#7a1f5c"
        grey = "0.45"
        for xs, ys in naive:
            ax.plot(xs, ys, "-", color=grey, lw=1.0, alpha=0.35)
        for xs, ys in trained[:-1]:
            ax.plot(xs, ys, "-", color=purple, lw=1.3, alpha=0.45)
        xs, ys = trained[-1]
        ax.plot(xs, ys, "-", color=purple, lw=2.0, alpha=0.95)
        mstep = max(1, xs.size // 40)
        ax.plot(xs[::mstep], ys[::mstep], "o", color=purple, markersize=3.5,
                markerfacecolor="none", markeredgewidth=0.9, alpha=0.85)
        ax.plot([xs[0]], [ys[0]], "o", color="#2ca02c", markersize=7,
                markeredgecolor="black", markeredgewidth=0.6)
        ax.plot([xs[-1]], [ys[-1]], "*", color="#f0c000", markersize=13,
                markeredgecolor="black", markeredgewidth=0.6)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.tick_params(labelsize=8)

        # Legend via proxy artists (one entry per track family + start/end).
        handles = [Line2D([], [], color=purple, lw=2.0, label=f"trained (n={len(trained)})")]
        if naive:
            handles.append(Line2D([], [], color=grey, lw=1.5, label=f"naïve (n={len(naive)})"))
        handles += [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="#2ca02c",
                   markeredgecolor="black", markersize=7, label="start"),
            Line2D([], [], marker="*", linestyle="none", markerfacecolor="#f0c000",
                   markeredgecolor="black", markersize=11, label="end"),
        ]
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.7)

        kw = self._init_kwargs
        phi = float(kw["swimmer_speed"]) / max(float(kw["flow_speed"]), 1e-9)
        ax.set_title(
            f"Φ={phi:.2g}   net Δy={ys[-1] - ys[0]:+.1f}",
            fontsize=9,
        )
        # NB: skip tight_layout — can stall with aspect="equal".
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()

    def close(self):
        if self._render_fig is not None:
            self._render_fig.clear()
            self._render_fig = None
            self._render_artists = {}


gym.register(
    id="FluidFrameTaylorGreenContinuous-v0",
    entry_point="envs:FluidFrameTaylorGreenContinuousEnv",
    max_episode_steps=None,
)

# StatePrediction-v0: action = predicted next obs, reward = -MSE (see prediction_env.py).
gym.register(
    id="StatePrediction-v0",
    entry_point="state_prediction.prediction_env:StatePredictionEnv",
    max_episode_steps=None,
)


class SharedNormalizeObservation(gym.ObservationWrapper):
    """Shared ``RunningMeanStd`` across vectorized workers (PPO multi-env)."""

    def __init__(self, env: gym.Env, obs_rms: RunningMeanStd, epsilon: float = 1e-8):
        super().__init__(env)
        self.obs_rms = obs_rms
        self.epsilon = epsilon

    def observation(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        self.obs_rms.update(x.reshape(1, -1))
        return (x - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)


class FrozenNormalizeObservation(gym.ObservationWrapper):
    """``SharedNormalizeObservation`` math without updating stats (for eval)."""

    def __init__(self, env: gym.Env, mean: np.ndarray, var: np.ndarray, epsilon: float = 1e-8):
        super().__init__(env)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.var = np.asarray(var, dtype=np.float64)
        self.epsilon = epsilon

    def observation(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        return (x - self.mean) / np.sqrt(self.var + self.epsilon)


def gym_make_kwargs(env_id: str) -> dict[str, Any]:
    """Extra kwargs for ``gym.make``; empty (env-specific config via env vars)."""
    return {}


def _is_fluidframe(env_id: str) -> bool:
    """FluidFrame envs use trajectory plots instead of RecordVideo."""
    return "FluidFrame" in env_id


def make_env(
    env_id: str,
    idx: int,
    capture_video: bool,
    run_name: str,
    gamma: float,
    normalize: bool = True,
    runs_dir: str = "runs",
    shared_obs_rms: RunningMeanStd | None = None,
) -> Callable[[], gym.Env]:
    """CleanRL-style env factory. ``normalize=False`` for off-policy algos."""

    def thunk():
        make_kwargs = gym_make_kwargs(env_id)
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array", **make_kwargs)
            if not _is_fluidframe(env_id):
                env = gym.wrappers.RecordVideo(env, f"{runs_dir}/{run_name}/videos")
        else:
            env = gym.make(env_id, **make_kwargs)
        if idx == 0 and _is_fluidframe(env_id) and isinstance(
            env.unwrapped, FluidFrameTaylorGreenContinuousEnv
        ):
            env.unwrapped._traj_log_enabled = True
        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        if normalize and isinstance(env.action_space, spaces.Box):
            env = gym.wrappers.ClipAction(env)
            if shared_obs_rms is not None:
                env = SharedNormalizeObservation(env, shared_obs_rms)
            else:
                env = gym.wrappers.NormalizeObservation(env)
            env = gym.wrappers.TransformObservation(env, lambda o: np.clip(o, -10, 10))
            env = gym.wrappers.NormalizeReward(env, gamma=gamma)
            env = gym.wrappers.TransformReward(env, lambda r: np.clip(r, -10, 10))
        elif isinstance(env.action_space, spaces.Box):
            env = gym.wrappers.ClipAction(env)
        return env

    return thunk


def find_wrapper(env: gym.Env, cls: type) -> gym.Wrapper | None:
    """Walk the wrapper chain and return the first instance of ``cls`` or None."""
    e: Any = env
    while True:
        if isinstance(e, cls):
            return e
        if hasattr(e, "env"):
            e = e.env
        else:
            return None


def run_eval(
    env_id: str,
    run_name: str,
    runs_dir: str,
    num_episodes: int,
    seed: int,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    obs_rms: Any | None = None,
) -> dict[str, float]:
    """Run eval episodes; ``policy_fn`` sees post-wrapper obs."""
    make_kwargs = gym_make_kwargs(env_id)
    fluidframe = _is_fluidframe(env_id)
    if fluidframe:
        env = gym.make(env_id, **make_kwargs)
    else:
        try:
            env = gym.make(env_id, render_mode="rgb_array", **make_kwargs)
            env = gym.wrappers.RecordVideo(
                env,
                f"{runs_dir}/{run_name}/eval_videos",
                episode_trigger=lambda ep: True,
                name_prefix="eval",
            )
        except Exception:
            env = gym.make(env_id, **make_kwargs)
    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if isinstance(env.action_space, spaces.Box):
        env = gym.wrappers.ClipAction(env)
        if obs_rms is not None:
            env = FrozenNormalizeObservation(
                env,
                np.asarray(obs_rms.mean),
                np.asarray(obs_rms.var),
            )
            env = gym.wrappers.TransformObservation(env, lambda o: np.clip(o, -10, 10))

    returns: list[float] = []
    lengths: list[float] = []
    try:
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=seed + 10_000 + ep)
            done = False
            while not done:
                action = policy_fn(np.asarray(obs, dtype=np.float32))
                obs, _, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                if "episode" in info:
                    returns.append(float(np.asarray(info["episode"]["r"]).item()))
                    lengths.append(float(np.asarray(info["episode"]["l"]).item()))
    finally:
        if fluidframe:
            base = find_wrapper(env, FluidFrameTaylorGreenContinuousEnv)
            if base is not None:
                base.log_last_trajectory(key="eval/trajectory")
        env.close()

    if not returns:
        return {}
    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns))
    mean_l = float(np.mean(lengths))
    n = float(len(returns))
    return {
        "eval/episodic_return_mean": mean_r,
        "eval/episodic_return_std": std_r,
        "eval/episodic_length_mean": mean_l,
        "eval/num_episodes": n
    }


# CLI: ``python -m envs <algo> --env-id <env-id> [flags...]``

_ALGO_CHOICES = ("ppo", "sac", "ddpg", "td3", "mpo", "dmpo")


def main() -> None:
    import argparse
    import importlib

    parser = argparse.ArgumentParser(
        prog="envs",
        description="Env-aware dispatcher: per-env flags → env vars, then rl.<algo>.main().",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    parser.add_argument("algo", choices=_ALGO_CHOICES,
                        help="Which rl/<algo>.py to invoke.")
    parser.add_argument("--env-id", required=True,
                        help="Gym env id (e.g. dm_control/acrobot-swingup-v0, "
                             "FluidFrameTaylorGreenContinuous-v0).")
    # FluidFrame-specific knobs. Only meaningful for FluidFrame env IDs;
    # silently ignored otherwise. Typed here so typos fail fast.
    parser.add_argument("--swimmer-speed", type=float, default=None,
                        help="[FluidFrame] v_s. Φ = swimmer_speed / flow_speed. "
                             "Upstream default 0.3.")
    parser.add_argument("--flow-speed", type=float, default=None,
                        help="[FluidFrame] u_0. Φ = swimmer_speed / flow_speed. "
                             "Upstream default 1.0.")
    parser.add_argument("--alignment-timescale", type=float, default=None,
                        help="[FluidFrame] swimmer alignment timescale. Upstream default 1.0.")
    parser.add_argument("--dt", type=float, default=None,
                        help="[FluidFrame] integrator step size. Upstream default 0.01.")
    args, remaining = parser.parse_known_args()

    # FluidFrame knobs → env vars (error if passed for other envs).
    if "FluidFrame" in args.env_id:
        if args.swimmer_speed is not None:
            os.environ["FLUIDFRAME_SWIMMER_SPEED"] = str(args.swimmer_speed)
        if args.flow_speed is not None:
            os.environ["FLUIDFRAME_FLOW_SPEED"] = str(args.flow_speed)
        if args.alignment_timescale is not None:
            os.environ["FLUIDFRAME_ALIGNMENT_TIMESCALE"] = str(args.alignment_timescale)
        if args.dt is not None:
            os.environ["FLUIDFRAME_DT"] = str(args.dt)
    else:
        bad = [
            name for name, val in (
                ("--swimmer-speed", args.swimmer_speed),
                ("--flow-speed", args.flow_speed),
                ("--alignment-timescale", args.alignment_timescale),
                ("--dt", args.dt),
            ) if val is not None
        ]
        if bad:
            parser.error(
                f"FluidFrame-only flag(s) {bad} passed but --env-id is "
                f"{args.env_id!r}. Drop the flags or switch envs."
            )

    sys.argv = [sys.argv[0], "--env-id", args.env_id, *remaining]
    importlib.import_module(f"rl.{args.algo}").main()


if __name__ == "__main__":
    main()
