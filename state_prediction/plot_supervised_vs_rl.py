"""Side-by-side supervised vs RL rollout on shared ground truth."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch


def _ar_rollout(predict_next, *, obs, acts, anchor, fs, steps, act_dim):
    """AR rollout from obs[anchor]; returns preds ``(steps, d)``."""
    d = obs.shape[-1]
    start_m = anchor - fs
    if start_m < 0:
        raise ValueError(f"anchor {anchor} < frame_stack {fs}; raise --start-cutoff")
    window = obs[start_m:anchor].flatten().astype(np.float32).copy()
    preds = []
    for t in range(steps):
        if act_dim > 0:
            idx = anchor + t - 1  # action that produced obs[anchor+t]
            a_src = (acts[idx] if 0 <= idx < acts.shape[0]
                     else np.zeros(act_dim, dtype=np.float32)).astype(np.float32)
        else:
            a_src = None
        next_obs = np.asarray(predict_next(window, a_src), dtype=np.float32).reshape(-1)[:d]
        preds.append(next_obs.copy())
        window = np.concatenate([window[d:], next_obs]).astype(np.float32)
    return np.stack(preds, axis=0)


def _coerce_int(v):
    """Coerce wandb config value to int, or None."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes"):
            return 1
        if s in ("0", "false", "no", ""):
            return 0
        try:
            return int(float(s))
        except ValueError:
            return None
    return None


def _resolve_run_ckpt(run_path: str) -> tuple[str, dict]:
    """Resolve wandb run path to (local checkpoint, env config)."""
    import wandb  # local import: only needed when a run path is passed

    api = wandb.Api()
    run = api.run(run_path)

    env_cfg: dict = {}
    for key, dest in (
        ("state_prediction/frame_stack", "frame_stack"),
        ("state_prediction/action_conditioning", "action_conditioning"),
        ("state_prediction/delta_action", "delta_action"),
        ("state_prediction/normalize_obs", "normalize_obs"),
        ("state_prediction/start_cutoff", "start_cutoff"),
    ):
        raw = run.config.get(key)
        if raw is None:
            raw = run.summary.get(key)
        ci = _coerce_int(raw)
        if ci is not None:
            env_cfg[dest] = ci

    ckpt_path = run.summary.get("checkpoint_path")
    if ckpt_path and os.path.isfile(ckpt_path):
        print(f"resolved {run_path} -> local {ckpt_path}")
        return ckpt_path, env_cfg
    # Fall back to wandb download.
    dest = Path("ckpts") / run.id
    dest.mkdir(parents=True, exist_ok=True)
    target = os.path.basename(ckpt_path) if ckpt_path else None
    pt_files = [f for f in run.files() if f.name.endswith((".pt", ".pth"))]
    if not pt_files:
        raise SystemExit(f"{run_path}: no checkpoint_path on disk and no .pt files in the run")
    f = next((f for f in pt_files if os.path.basename(f.name) == target), pt_files[0])
    f.download(root=str(dest), replace=True)
    local = dest / f.name
    print(f"resolved {run_path} -> downloaded {local}")
    return str(local), env_cfg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", default=None,
                   help="dataset to roll out on (required unless --from-npz)")
    p.add_argument("--supervised-ckpt", default=None)
    p.add_argument("--supervised-run", default=None,
                   help="wandb run path (entity/project/run_id) for the supervised model; "
                        "resolves to its checkpoint. Alternative to --supervised-ckpt.")
    p.add_argument("--rl-ckpt", default=None)
    p.add_argument("--rl-run", default=None,
                   help="wandb run path (entity/project/run_id) for the RL model; "
                        "resolves to its checkpoint. Alternative to --rl-ckpt.")
    p.add_argument("--episode", type=int, default=0, help="index into the val split")
    p.add_argument("--horizon", type=int, default=1000)
    p.add_argument("--start-cutoff", type=int, default=None,
                   help="override the env's transient cutoff (anchor); default uses it")
    p.add_argument("--frame-stack", type=int, default=None)
    p.add_argument("--action-conditioning", type=int, default=None)
    p.add_argument("--delta-action", type=int, default=None)
    p.add_argument("--normalize-obs", type=int, default=None)
    p.add_argument("--out", required=True, help="output figure path (.png/.pdf)")
    p.add_argument("--error-logy", action="store_true",
                   help="log-scale the y-axis of the per-dimension error figure")
    p.add_argument("--teaser", action="store_true",
                   help="also write the swimmer 2D-trajectory teaser "
                        "(<out>_teaser.<ext>) for the Figure 1 overview panel: "
                        "GT vs both predictors' paths, reconstructed by "
                        "integrating the predicted heading (FluidFrame) or read "
                        "from x,y obs dims (point_mass)")
    p.add_argument("--from-npz", default=None,
                   help="re-render the overlay / error / teaser figures from a "
                        "previously saved <out>.npz (truth, pred_sup, pred_rl, "
                        "env_id) without loading checkpoints or rolling out")
    args = p.parse_args()

    if args.from_npz:
        import matplotlib.pyplot as plt
        from state_prediction.viz import (
            obs_labels_for_env, plot_error_overlay, plot_rollout_overlay,
            plot_teaser_trajectory,
        )
        z = np.load(os.path.abspath(os.path.expanduser(args.from_npz)))
        truth, pred_sup, pred_rl = z["truth"], z["pred_sup"], z["pred_rl"]
        env_id = str(z["env_id"]) if "env_id" in z else ""
        d = int(truth.shape[1])
        labels = obs_labels_for_env(env_id, d)
        eid = env_id.lower()
        task = ("PointMass" if ("point_mass" in eid or "pointmass" in eid)
                else "FluidFrame" if "fluidframe" in eid else "Rollout")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)

        fig = plot_rollout_overlay(
            truth, [pred_sup, pred_rl], series_labels=["Teacher Forcing", "RL"],
            labels=labels, ylabel="State value", suptitle=f"{task} Rollouts",
        )
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")

        err_fig = plot_error_overlay(
            truth, [pred_sup, pred_rl], series_labels=["Teacher Forcing", "RL"],
            labels=labels, ylabel="Absolute error",
            suptitle=f"{task} Rollout Error", logy=args.error_logy,
        )
        err_out = out.with_name(f"{out.stem}_error{out.suffix}")
        err_fig.savefig(err_out, dpi=150, bbox_inches="tight")
        plt.close(err_fig)
        print(f"wrote {err_out}")

        if args.teaser:
            if "point_mass" in eid or "pointmass" in eid:
                pos_dims, heading_dims = (0, 1), None
            else:
                pos_dims, heading_dims = None, (1, 2)
            t_fig = plot_teaser_trajectory(
                truth, [pred_sup, pred_rl], series_labels=["Teacher Forcing", "RL"],
                pos_dims=pos_dims, heading_dims=heading_dims,
            )
            t_out = out.with_name(f"{out.stem}_teaser{out.suffix}")
            t_fig.savefig(t_out, dpi=200, bbox_inches="tight")
            plt.close(t_fig)
            print(f"wrote {t_out}")
        return

    if not args.dataset_dir:
        p.error("--dataset-dir is required unless --from-npz is given")

    if bool(args.supervised_ckpt) == bool(args.supervised_run):
        p.error("pass exactly one of --supervised-ckpt / --supervised-run")
    if bool(args.rl_ckpt) == bool(args.rl_run):
        p.error("pass exactly one of --rl-ckpt / --rl-run")
    if args.supervised_run:
        args.supervised_ckpt, _ = _resolve_run_ckpt(args.supervised_run)
    rl_env_cfg: dict = {}
    if args.rl_run:
        args.rl_ckpt, rl_env_cfg = _resolve_run_ckpt(args.rl_run)

    try:
        from state_prediction.ar_spread import _infer_wrapper_config
        ac, fs = _infer_wrapper_config(
            args.rl_ckpt, args.dataset_dir,
            None if args.action_conditioning is None else bool(args.action_conditioning),
            int(args.frame_stack) if args.frame_stack else 0,
        )
        if (args.action_conditioning, args.frame_stack) != (int(ac), fs):
            print(f"resolved from RL actor shape: action_conditioning={int(ac)} "
                  f"frame_stack={fs} (overrides flags/fallback)")
        args.action_conditioning, args.frame_stack = int(ac), int(fs)
    except Exception as e:
        print(f"actor-shape auto-detect skipped ({e}); using flags/fallback")

    fallback = {"frame_stack": 1, "action_conditioning": 0, "delta_action": 1, "normalize_obs": 0}
    for name in ("frame_stack", "action_conditioning", "delta_action", "normalize_obs"):
        if getattr(args, name) is not None:
            continue  # explicit override
        if name in rl_env_cfg:
            setattr(args, name, rl_env_cfg[name])
            print(f"inferred --{name.replace('_', '-')} {rl_env_cfg[name]} from RL run")
        else:
            setattr(args, name, fallback[name])
    if args.start_cutoff is None and "start_cutoff" in rl_env_cfg:
        args.start_cutoff = rl_env_cfg["start_cutoff"]

    os.environ["STATE_PREDICTION_FRAME_STACK"] = str(args.frame_stack)
    os.environ["STATE_PREDICTION_ACTION_CONDITIONING"] = str(args.action_conditioning)
    os.environ["STATE_PREDICTION_DELTA_ACTION"] = str(args.delta_action)
    os.environ["STATE_PREDICTION_NORMALIZE_OBS"] = str(args.normalize_obs)
    os.environ.setdefault("STATE_PREDICTION_DATASET_DIR", args.dataset_dir)

    import matplotlib.pyplot as plt

    from eval import load_policy_fn
    from state_prediction.models import MLPDynamics
    from state_prediction.prediction_env import StatePredictionEnv
    from state_prediction.viz import (
        obs_labels_for_env, plot_error_overlay, plot_rollout_overlay,
        plot_teaser_trajectory,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = StatePredictionEnv(dataset_dir=args.dataset_dir, split="val")
    ep = args.episode
    if ep >= len(env._episodes):
        raise SystemExit(f"--episode {ep} out of range (val has {len(env._episodes)})")
    obs = np.asarray(env._episodes[ep], dtype=np.float32)        # (T+1, d)
    acts = np.asarray(env._episode_actions[ep], dtype=np.float32)  # (T, act_dim)
    d = env.obs_dim
    rl_fs = env.frame_stack
    low, high = env.action_space.low, env.action_space.high

    sup_ckpt = torch.load(args.supervised_ckpt, map_location="cpu", weights_only=False)
    sa = sup_ckpt.get("args", {}) or {}
    sup_act_dim = int(sup_ckpt.get("action_dim", 0)) if sa.get("action_conditioning", True) else 0
    sup_fs = int(sa.get("frame_stack", 1))
    model = MLPDynamics(
        obs_dim=int(sup_ckpt.get("obs_dim", d)),
        frame_stack=sup_fs,
        action_dim=sup_act_dim,
        hidden_dim=int(sa.get("hidden_dim", 256)),
        num_hidden_layers=int(sa.get("num_hidden_layers", 2)),
        predict_delta=bool(sa.get("predict_delta", True)),
        activation=str(sa.get("activation", "silu")),
    ).to(device)
    model.load_state_dict(sup_ckpt["model"])
    model.eval()

    pol = load_policy_fn(args.rl_ckpt, device=device)
    policy_fn, obs_rms = pol["policy_fn"], pol["obs_rms"]

    def _norm(o):
        if obs_rms is None:
            return o
        mean = np.asarray(obs_rms.mean, dtype=np.float32)
        var = np.asarray(obs_rms.var, dtype=np.float32)
        return np.clip((o - mean) / np.sqrt(var + 1e-8), -10.0, 10.0).astype(np.float32)

    cutoff = args.start_cutoff if args.start_cutoff is not None else env.start_cutoff
    anchor = max(int(cutoff), sup_fs, rl_fs)
    anchor = min(anchor, obs.shape[0] - 1)
    steps = min(int(args.horizon), obs.shape[0] - anchor)
    if steps <= 0:
        raise SystemExit("no rollout steps available; lower --start-cutoff/--horizon")
    truth = obs[anchor:anchor + steps]

    def rl_predict(window, a_src):
        obs_in = window if env.act_dim == 0 else np.concatenate([window, a_src])
        a = np.asarray(policy_fn(_norm(obs_in)), dtype=np.float32).reshape(-1)[:d]
        a = np.clip(a, low, high)
        return (window[-d:] + a) if env.delta_action else a

    def sup_predict(window, a_src):
        x = torch.as_tensor(window, dtype=torch.float32, device=device).unsqueeze(0)
        if sup_act_dim > 0:
            at = torch.as_tensor(a_src, dtype=torch.float32, device=device).unsqueeze(0)
            out = model(x, at)
        else:
            out = model(x)
        return out.squeeze(0).detach().cpu().numpy()

    pred_rl = _ar_rollout(rl_predict, obs=obs, acts=acts, anchor=anchor,
                          fs=rl_fs, steps=steps, act_dim=env.act_dim)
    pred_sup = _ar_rollout(sup_predict, obs=obs, acts=acts, anchor=anchor,
                           fs=sup_fs, steps=steps, act_dim=sup_act_dim)

    labels = obs_labels_for_env(env.source_env_id, d)
    fig = plot_rollout_overlay(
        truth, [pred_sup, pred_rl],
        series_labels=["Teacher Forcing", "RL"],
        labels=labels,
        ylabel="State value",
        suptitle="FluidFrame Rollouts",
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out.with_suffix(".npz"), truth=truth, pred_sup=pred_sup, pred_rl=pred_rl,
        env_id=str(env.source_env_id or ""),
    )
    print(f"wrote {out.with_suffix('.npz')}")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}  (anchor={anchor}, steps={steps}, obs_dim={d})")

    err_fig = plot_error_overlay(
        truth, [pred_sup, pred_rl],
        series_labels=["Teacher Forcing", "RL"],
        labels=labels,
        ylabel="Absolute error",
        suptitle="FluidFrame Rollout Error",
        logy=args.error_logy,
    )
    err_out = out.with_name(f"{out.stem}_error{out.suffix}")
    err_fig.savefig(err_out, dpi=150, bbox_inches="tight")
    plt.close(err_fig)
    print(f"wrote {err_out}")

    if args.teaser:
        eid = (env.source_env_id or "").lower()
        if "point_mass" in eid or "pointmass" in eid:
            pos_dims, heading_dims = (0, 1), None
        else:  # FluidFrame (and any heading-based swimmer)
            pos_dims, heading_dims = None, (1, 2)
        t_fig = plot_teaser_trajectory(
            truth, [pred_sup, pred_rl],
            series_labels=["Teacher Forcing", "RL"],
            pos_dims=pos_dims, heading_dims=heading_dims,
        )
        t_out = out.with_name(f"{out.stem}_teaser{out.suffix}")
        t_fig.savefig(t_out, dpi=200, bbox_inches="tight")
        plt.close(t_fig)
        print(f"wrote {t_out}")


if __name__ == "__main__":
    main()
