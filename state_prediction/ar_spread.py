"""AR-MSE-vs-horizon plot: supervised vs RL checkpoint."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import tyro

import envs as _envs  # noqa: F401  (registers StatePrediction-v0 + source envs)


_SUP_COLOR = "#D55E00"
_RL_COLOR = "#0072B2"
_SUP_LABEL = "Teacher Forcing"
_RL_LABEL = "RL"
_BAND_DESC = {
    "stderr": "mean, shaded: $\\pm$ s.e.m.",
    "std": "mean, shaded: $\\pm$ 1 s.d.",
    "pct": "mean, shaded: 10-90th pct.",
    "iqr": "median, shaded: IQR (25-75%)",
    "lines": "bold: mean,  faint: each trajectory",
}


@dataclass
class Args:
    rl_ckpt: str = ""
    supervised_ckpt: str = ""
    dataset_dir: str = ""  # empty → RL checkpoint env config
    n_rollouts: int = 0  # 0 = every trajectory in split once
    horizon: int = 0  # 0 → checkpoint horizon
    seed: int = 0
    split: str = "val"
    # Wrapper flags (not in checkpoint sidecar); ac/fs auto-detected if unset.
    action_conditioning: bool | None = None
    frame_stack: int = 0
    delta_action: bool = True
    normalize_obs: bool = False
    clip_actions: bool = True
    start_cutoff: int = 0
    band: str = "stderr"  # stderr | std | pct | iqr | lines
    logy: bool = False
    title: str = "Autoregressive rollout error"
    teacher_force: bool = False
    out: str = ""
    from_npz: str = ""  # re-render from saved .npz

    cuda: bool = True


def _supervised_policy_fn(ckpt_path: str, device, act_dim: int):
    """Supervised checkpoint as delta-mode policy_fn."""
    from state_prediction.warmstart import load_supervised_mlp

    mlp = load_supervised_mlp(ckpt_path).to(device).eval()
    win_dim = mlp.obs_dim * mlp.frame_stack
    if not mlp.predict_delta:
        raise ValueError(
            "supervised model was trained with predict_delta=False; the env runs "
            "in delta-action mode, so retrain the predictor with --predict-delta "
            "(or extend this script for absolute-action mode)."
        )

    def policy_fn(obs_in: np.ndarray) -> np.ndarray:
        obs_in = np.asarray(obs_in, dtype=np.float32).reshape(-1)
        win = torch.as_tensor(obs_in[:win_dim], device=device).unsqueeze(0)
        act_t = None
        if mlp.action_dim > 0:
            act_t = torch.as_tensor(obs_in[win_dim : win_dim + mlp.action_dim],
                                    device=device).unsqueeze(0)
        with torch.no_grad():
            # Env re-adds current obs; return increment only.
            x_full = torch.cat([win, act_t], dim=-1) if act_t is not None else win
            delta = mlp.net(x_full)
        return delta.cpu().numpy().squeeze(0)

    return policy_fn


def _actor_input_dim(rl_ckpt: str) -> int:
    """Actor first-layer in_features."""
    from eval import _resolve_checkpoint_path

    ckpt = torch.load(_resolve_checkpoint_path(rl_ckpt), map_location="cpu", weights_only=False)
    sd = ckpt.get("actor") or ckpt.get("agent") or {}
    for k, v in sd.items():
        if k.endswith(("trunk.0.weight", "actor.0.weight")) or k == "trunk.0.weight":
            return int(v.shape[1])
    # Fallback: first 2-D weight tensor.
    for v in sd.values():
        if hasattr(v, "ndim") and v.ndim == 2:
            return int(v.shape[1])
    raise ValueError(f"could not read actor input dim from {rl_ckpt}")


def _infer_wrapper_config(rl_ckpt, dataset_dir, action_conditioning, frame_stack):
    """Match StatePrediction obs dim to saved actor."""
    import json
    from pathlib import Path

    meta = json.loads((Path(dataset_dir).expanduser() / "metadata.json").read_text())
    obs_dim = int(meta["obs_dim"])
    act_dim = int(meta.get("act_dim", 0))
    in_dim = _actor_input_dim(rl_ckpt)

    candidates = []
    for ac in (True, False):
        extra = act_dim if ac else 0
        rem = in_dim - extra
        if rem > 0 and rem % obs_dim == 0:
            candidates.append((ac, rem // obs_dim))
    if not candidates:
        raise ValueError(
            f"actor input dim {in_dim} is not f*{obs_dim}(+{act_dim}) for any "
            f"frame_stack; obs_dim/act_dim from metadata may be wrong, or the "
            f"checkpoint/dataset disagree."
        )

    want_ac = action_conditioning
    want_fs = frame_stack if frame_stack and frame_stack > 0 else None
    for ac, fs in candidates:
        if (want_ac is None or want_ac == ac) and (want_fs is None or want_fs == fs):
            return ac, fs
    raise ValueError(
        f"requested action_conditioning={want_ac} frame_stack={want_fs} is "
        f"inconsistent with actor input dim {in_dim} (obs_dim={obs_dim}, "
        f"act_dim={act_dim}); valid combos: {candidates}"
    )


def _band(mat: np.ndarray, kind: str):
    """Return (center, lo, hi) over axis 0 (rollouts), ignoring NaN-padded tails."""
    mean = np.nanmean(mat, axis=0)
    n = np.sum(~np.isnan(mat), axis=0).clip(min=1)
    if kind == "std":
        s = np.nanstd(mat, axis=0)
        return mean, mean - s, mean + s
    if kind == "pct":  # mean line, 10-90th percentile spread (log-safe)
        lo = np.nanpercentile(mat, 10, axis=0)
        hi = np.nanpercentile(mat, 90, axis=0)
        return mean, lo, hi
    if kind == "iqr":  # median line, 25-75th percentile spread
        lo = np.nanpercentile(mat, 25, axis=0)
        hi = np.nanpercentile(mat, 75, axis=0)
        return np.nanmedian(mat, axis=0), lo, hi
    # stderr (default): SEM of the mean.
    sem = np.nanstd(mat, axis=0) / np.sqrt(n)
    return mean, mean - sem, mean + sem


def main() -> None:
    args = tyro.cli(Args)

    if args.from_npz.strip():
        if not args.out.strip():
            raise SystemExit("--out is required when using --from-npz")
        z = np.load(os.path.abspath(os.path.expanduser(args.from_npz)))
        sup_mat, rl_mat = z["supervised"], z["rl"]
        H = int(z["horizon"][-1]) if "horizon" in z else sup_mat.shape[1]
        rl_algo = str(z["rl_algo"]) if "rl_algo" in z else "rl"
        out = os.path.abspath(os.path.expanduser(args.out))
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        _render(sup_mat, rl_mat, H, args, rl_algo, str(z.get("dataset", "")), out)
        print(f"ar_spread: re-rendered {out}.pdf / .png from {args.from_npz}")
        return

    if not args.rl_ckpt.strip() or not args.supervised_ckpt.strip():
        raise SystemExit("pass both --rl-ckpt and --supervised-ckpt")
    if not args.out.strip():
        raise SystemExit("--out is required")
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    from eval import load_policy_fn, _apply_env_config_from_checkpoint
    from state_prediction.prediction_env import StatePredictionEnv

    _apply_env_config_from_checkpoint(args.rl_ckpt)
    dataset_dir = (args.dataset_dir.strip()
                   or os.environ.get("STATE_PREDICTION_DATASET_DIR", ""))
    if not dataset_dir:
        raise SystemExit("no dataset: pass --dataset-dir (none recorded in the env)")
    dataset_dir = os.path.abspath(os.path.expanduser(dataset_dir))
    os.environ["STATE_PREDICTION_DATASET_DIR"] = dataset_dir

    ac, fs = _infer_wrapper_config(
        args.rl_ckpt, dataset_dir, args.action_conditioning, args.frame_stack
    )
    print(f"ar_spread: wrapper config -> action_conditioning={ac} frame_stack={fs} "
          f"delta_action={args.delta_action} normalize_obs={args.normalize_obs}")
    os.environ["STATE_PREDICTION_FRAME_STACK"] = str(fs)
    os.environ["STATE_PREDICTION_ACTION_CONDITIONING"] = "1" if ac else "0"
    os.environ["STATE_PREDICTION_DELTA_ACTION"] = "1" if args.delta_action else "0"
    os.environ["STATE_PREDICTION_NORMALIZE_OBS"] = "1" if args.normalize_obs else "0"
    os.environ["STATE_PREDICTION_CLIP_ACTIONS"] = "1" if args.clip_actions else "0"
    os.environ["STATE_PREDICTION_START_CUTOFF"] = str(args.start_cutoff)
    if args.horizon > 0:
        os.environ["STATE_PREDICTION_HORIZON"] = str(args.horizon)

    rl_info = load_policy_fn(args.rl_ckpt, device=device)

    # Build as the deterministic eval env so episode_length is forced to the
    # rollout horizon and the source-env labels are available for the plot.
    os.environ["STATE_PREDICTION_EVAL"] = "1"
    env = StatePredictionEnv(split=args.split)
    H = env._rollout_horizon
    print(f"ar_spread: dataset={env.dataset_dir.name} split={args.split} "
          f"horizon={H} frame_stack={env.frame_stack} act_cond={env.act_dim > 0} "
          f"delta={env.delta_action} normalize_obs={env.normalize_obs} "
          f"n_episodes={len(env._episodes)}")

    sup_fn = _supervised_policy_fn(args.supervised_ckpt, device, env.act_dim)

    if args.n_rollouts and args.n_rollouts > 0:
        # Random sampling with replacement; SAME seed ⇒ both policies roll out the
        # identical (episode, start) pairs, so the comparison is paired.
        sup_mat = env.sample_ar_mse(sup_fn, obs_rms=None, n_rollouts=args.n_rollouts,
                                    seed=args.seed, teacher_force=args.teacher_force)
        rl_mat = env.sample_ar_mse(rl_info["policy_fn"], obs_rms=rl_info["obs_rms"],
                                   n_rollouts=args.n_rollouts, seed=args.seed,
                                   teacher_force=args.teacher_force)
    else:
        # Full coverage: every trajectory in the split, one rollout each (both
        # policies see the same set inherently).
        sup_mat = env.all_episodes_ar_mse(sup_fn, obs_rms=None,
                                          teacher_force=args.teacher_force)
        rl_mat = env.all_episodes_ar_mse(rl_info["policy_fn"], obs_rms=rl_info["obs_rms"],
                                         teacher_force=args.teacher_force)
    print(f"ar_spread: {sup_mat.shape[0]} rollouts over split '{args.split}'")

    out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(
        out + ".npz",
        horizon=np.arange(1, H + 1),
        supervised=sup_mat, rl=rl_mat,
        rl_algo=rl_info["algo"], band=args.band, dataset=env.dataset_dir.name,
    )

    _render(sup_mat, rl_mat, H, args, rl_info["algo"], env.dataset_dir.name, out)
    print(f"ar_spread: wrote {out}.pdf / .png / .npz")


def _draw_panel(ax, sup_mat, rl_mat, H, band, logy):
    """Draw supervised + RL curves with spread band on one axis."""
    x = np.arange(1, H + 1)
    for mat, color, label in (
        (sup_mat, _SUP_COLOR, _SUP_LABEL),
        (rl_mat, _RL_COLOR, _RL_LABEL),
    ):
        if band == "lines":
            alpha = float(np.clip(4.0 / max(mat.shape[0], 1), 0.14, 0.5))
            for row in mat:
                yy = np.clip(row, 1e-12, None) if logy else row
                ax.plot(x, yy, color=color, linewidth=0.7, alpha=alpha, zorder=1,
                        solid_capstyle="round")
            ax.plot(x, np.nanmean(mat, axis=0), color=color, linewidth=2.6,
                    label=label, solid_capstyle="round", zorder=4)
            continue
        center, lo, hi = _band(mat, band)
        if logy:  # keep the band strictly positive for the log axis
            lo = np.clip(lo, 1e-12, None)
        # Light fill + thin colored edges so each band's extent stays readable
        # even where the two overlap (a plain overlap reads as a muddy block).
        ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0, zorder=1)
        ax.plot(x, lo, color=color, linewidth=0.7, alpha=0.5, zorder=2)
        ax.plot(x, hi, color=color, linewidth=0.7, alpha=0.5, zorder=2)
        ax.plot(x, center, color=color, linewidth=2.6, label=label,
                solid_capstyle="round", zorder=4)

    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Rollout Horizon")
    ax.set_xlim(1, H)
    ax.margins(x=0)
    ax.grid(True, alpha=0.28, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _rcparams():
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13,
        "legend.fontsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.linewidth": 0.9, "figure.dpi": 150,
    })
    return plt


def _render(sup_mat, rl_mat, H, args, rl_algo, dataset, out):
    plt = _rcparams()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    _draw_panel(ax, sup_mat, rl_mat, H, args.band, args.logy)
    ax.set_ylabel("Prediction MSE")

    # Two-entry key with the sample-size + band description as the legend title,
    # pinned to the lower-right whitespace with a light frame for legibility.
    n_eff = sup_mat.shape[0]  # actual count: full-split trajectories, or sampled
    # Full-coverage mode is one rollout per trajectory ("trajectories"); the
    # n_rollouts>0 mode samples windows with replacement ("rollouts").
    noun = "rollouts" if (args.n_rollouts and args.n_rollouts > 0) else "trajectories"
    leg = ax.legend(
        frameon=True, framealpha=0.9, edgecolor="0.85", loc="lower right",
        fontsize=12, title=f"$n={n_eff}$ {noun},  {_BAND_DESC[args.band]}",
        title_fontsize=10, handlelength=1.6, handletextpad=0.6,
        labelspacing=0.5, borderaxespad=0.8,
    )
    leg.get_title().set_color("0.35")
    leg._legend_box.align = "left"  # left-justify the title over the keys
    for line in leg.get_lines():
        line.set_linewidth(2.6)
    if args.title.strip():
        ax.set_title(args.title, fontsize=14, fontweight="medium", pad=10)
    fig.savefig(out + ".pdf", bbox_inches="tight")
    fig.savefig(out + ".png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
