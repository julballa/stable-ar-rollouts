"""Train a next-state predictor on collected trajectories."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import tyro
import wandb
from torch.utils.data import DataLoader

from state_prediction.dataset import (
    EpisodeDataset,
    TrajectoryPairDataset,
    collate_episodes,
)
from state_prediction.models import MLPDynamics
from state_prediction.viz import (
    jitter_metric,
    obs_labels_for_env,
    plot_error_panel,
    plot_rollout_panels,
    sanitize_key,
)


@dataclass
class Args:
    dataset_dir: str
    """Path to a directory produced by ``data.collect``."""

    run_name: str = ""
    """Defaults to ``<dataset_name>__mlp_hH_lL__<ts>``."""
    runs_dir: str = "runs"

    hidden_dim: int = 256
    num_hidden_layers: int = 2
    predict_delta: bool = True
    activation: str = "silu"
    frame_stack: int = 1
    """How many consecutive raw obs to stack as input. 1 = memoryless baseline."""
    action_conditioning: bool = False
    """Concat source action a_t to input (closed-loop dynamics if False)."""

    normalize_obs: bool = False
    """Per-dim obs standardization (train-split stats). Match on RL side."""

    batch_size: int = 256
    num_epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 0.0
    seed: int = 1
    cuda: bool = True
    num_workers: int = 0

    val_every: int = 1
    ar_every: int = 5
    horizon: int = 200
    """Shared rollout horizon for AR curve and viz panels."""
    ar_horizons: tuple[int, ...] = field(default_factory=lambda: (1, 5, 10, 25, 50, 100, 200))
    """Spotlight depths for named scalar metrics (clamped to --horizon)."""
    ar_max_episodes: int = 32

    wandb_project: str = "stable-ar-rollouts-prediction"
    wandb_entity: str | None = None
    wandb_mode: str = "online"
    wandb_group: str = ""
    save_model: bool = True


def _epoch_pass(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    use_action: bool = False,
) -> float:
    """One loader pass; returns mean MSE."""
    train = optimizer is not None
    model.train(train)
    total_mse = 0.0
    total_n = 0
    grad_ctx = torch.enable_grad() if train else torch.no_grad()
    with grad_ctx:
        for batch in loader:
            if use_action:
                obs_t, action_t, obs_tp1 = batch
                obs_t = obs_t.to(device, non_blocking=True)
                action_t = action_t.to(device, non_blocking=True)
                obs_tp1 = obs_tp1.to(device, non_blocking=True)
                pred = model(obs_t, action_t)
            else:
                obs_t, obs_tp1 = batch
                obs_t = obs_t.to(device, non_blocking=True)
                obs_tp1 = obs_tp1.to(device, non_blocking=True)
                pred = model(obs_t)
            mse = ((pred - obs_tp1) ** 2).mean()
            if train:
                optimizer.zero_grad()
                mse.backward()
                optimizer.step()
            bs = obs_t.shape[0]
            total_mse += mse.item() * bs
            total_n += bs
    return total_mse / max(1, total_n)


def _per_step_metrics(
    model: torch.nn.Module,
    episode_obs: torch.Tensor,
    device: torch.device,
    frame_stack: int = 1,
    episode_actions: torch.Tensor | None = None,
) -> np.ndarray:
    """Per-timestep 1-step MSE; NaN where history is insufficient."""
    model.eval()
    fs = int(frame_stack)
    B, T_plus_1, d = episode_obs.shape
    mse_per_t = np.full(T_plus_1 - 1, float("nan"), dtype=np.float32)
    use_action = episode_actions is not None
    with torch.no_grad():
        for t in range(fs - 1, T_plus_1 - 1):
            window = episode_obs[:, t - fs + 1 : t + 1].to(device)         # (B, fs, d)
            window_flat = window.reshape(B, fs * d)
            target = episode_obs[:, t + 1].to(device)                      # (B, d)
            mask = ~(torch.isnan(window_flat).any(dim=-1) | torch.isnan(target[:, 0]))
            if use_action:
                action_t = episode_actions[:, t].to(device)                # (B, act_dim)
                mask = mask & ~torch.isnan(action_t).any(dim=-1)
            if mask.any():
                if use_action:
                    pred = model(window_flat[mask], action_t[mask])
                else:
                    pred = model(window_flat[mask])
                mse_per_t[t] = float(((pred - target[mask]) ** 2).mean().item())
    return mse_per_t


def _ar_rollout_trajectories(
    model: torch.nn.Module,
    episode_obs: torch.Tensor,
    horizon: int,
    device: torch.device,
    frame_stack: int = 1,
    n_episodes: int = 4,
    episode_actions: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """AR rollout viz arrays ``(truths, preds)``."""
    model.eval()
    fs = int(frame_stack)
    B = min(int(n_episodes), episode_obs.shape[0])
    T_plus_1 = episode_obs.shape[1]
    d = episode_obs.shape[-1]
    H = min(int(horizon), T_plus_1 - fs)
    use_action = episode_actions is not None

    sub = episode_obs[:B, : fs + H]                                # (B, fs+H, d)
    buffer = sub[:, :fs].reshape(B, fs * d).to(device)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for h in range(H):
            if use_action:
                action_t = episode_actions[:B, fs + h - 1].to(device)
                next_pred = model(buffer, action_t)
            else:
                next_pred = model(buffer)
            preds.append(next_pred.cpu().numpy())
            buffer = torch.cat([buffer[:, d:], next_pred], dim=-1)

    pred_traj = np.stack(preds, axis=0).transpose(1, 0, 2)          # (B, H, d)
    true_traj = sub[:, fs:].cpu().numpy()                           # (B, H, d)
    return true_traj, pred_traj


def _ar_rollout_metrics(
    model: torch.nn.Module,
    episode_obs: torch.Tensor,
    horizons: tuple[int, ...],
    device: torch.device,
    frame_stack: int = 1,
    episode_actions: torch.Tensor | None = None,
) -> dict[int, float]:
    """Open-loop rollout MSE at each requested horizon."""
    model.eval()
    fs = int(frame_stack)
    B, T_plus_1, d = episode_obs.shape
    mse_per_step = torch.full((T_plus_1,), float("nan"), device=device)
    use_action = episode_actions is not None
    with torch.no_grad():
        if T_plus_1 < fs:
            return {h: float("nan") for h in horizons}
        buffer = episode_obs[:, :fs].reshape(B, fs * d).to(device)
        max_h = T_plus_1 - fs
        for h in range(1, max_h + 1):
            if use_action:
                action_t = episode_actions[:, fs + h - 2].to(device)   # action that produces obs[fs-1+h]
                next_pred = model(buffer, action_t)
            else:
                next_pred = model(buffer)
            gt = episode_obs[:, fs - 1 + h].to(device)                 # (B, d)
            mask = ~torch.isnan(gt[:, 0])
            if mask.any():
                mse_per_step[h] = ((next_pred[mask] - gt[mask]) ** 2).mean()
            buffer = torch.cat([buffer[:, d:], next_pred], dim=-1)
    return {
        h: float(mse_per_step[h].item()) if (h < T_plus_1 and not torch.isnan(mse_per_step[h])) else float("nan")
        for h in horizons
    }


def _ar_mean_mse(
    model: torch.nn.Module,
    episode_obs: torch.Tensor,
    horizon: int,
    device: torch.device,
    frame_stack: int = 1,
    episode_actions: torch.Tensor | None = None,
) -> float:
    """Mean per-step AR MSE (``predict/ar_mse_per_step`` metric)."""
    model.eval()
    fs = int(frame_stack)
    B, T_plus_1, d = episode_obs.shape
    use_action = episode_actions is not None
    H = min(int(horizon), T_plus_1 - fs)
    if H <= 0:
        return float("nan")
    step_mses: list[float] = []
    with torch.no_grad():
        buffer = episode_obs[:, :fs].reshape(B, fs * d).to(device)
        for h in range(1, H + 1):
            if use_action:
                action_t = episode_actions[:, fs + h - 2].to(device)
                next_pred = model(buffer, action_t)
            else:
                next_pred = model(buffer)
            gt = episode_obs[:, fs - 1 + h].to(device)
            mask = ~torch.isnan(gt[:, 0])
            if mask.any():
                step_mses.append(float(((next_pred[mask] - gt[mask]) ** 2).mean().item()))
            buffer = torch.cat([buffer[:, d:], next_pred], dim=-1)
    return float(np.mean(step_mses)) if step_mses else float("nan")


def main() -> None:
    args = tyro.cli(Args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    dataset_dir = Path(args.dataset_dir).resolve()
    metadata = json.loads((dataset_dir / "metadata.json").read_text())
    obs_dim = int(metadata["obs_dim"])

    run_name = (
        args.run_name.strip()
        or f"{dataset_dir.name}__mlp_h{args.hidden_dim}_l{args.num_hidden_layers}__{int(time.time())}"
    )
    run_dir = Path(args.runs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        config={
            **vars(args),
            "obs_dim": obs_dim,
            "dataset_meta": metadata,
            # Mirror StatePredictionEnv wandb keys for cross-run filtering.
            "state_prediction/frame_stack": args.frame_stack,
            "state_prediction/normalize_obs": args.normalize_obs,
            "state_prediction/dataset_dir": str(dataset_dir),
            "state_prediction/training_mode": "supervised",
            "state_prediction/sweep_group": args.wandb_group or None,
            "predict/method": "supervised",
            "predict/horizon": int(args.horizon),
            "predict/dataset": dataset_dir.name,
        },
        name=run_name,
        group=args.wandb_group or None,
        save_code=True,
        dir=args.runs_dir,
    )

    act_dim_in_data = int(metadata.get("act_dim", 0))
    action_dim = act_dim_in_data if args.action_conditioning else 0
    use_action = action_dim > 0

    # Per-dim obs normalization (stats from train split).
    obs_stats = None
    if args.normalize_obs:
        from state_prediction.dataset import obs_norm_stats

        obs_stats = obs_norm_stats(dataset_dir, split="train")
        print(f"normalize_obs: min-max normalizing {obs_stats[0].shape[0]} obs dims to [-1,1] (train-split range)")

    train_ds = TrajectoryPairDataset(
        dataset_dir, split="train", frame_stack=args.frame_stack, include_action=use_action,
        obs_stats=obs_stats,
    )
    val_ds = TrajectoryPairDataset(
        dataset_dir, split="val", frame_stack=args.frame_stack, include_action=use_action,
        obs_stats=obs_stats,
    )
    test_ds = TrajectoryPairDataset(
        dataset_dir, split="test", frame_stack=args.frame_stack, include_action=use_action,
        obs_stats=obs_stats,
    )
    ar_ds = EpisodeDataset(dataset_dir, split="val", max_episodes=args.ar_max_episodes,
                           obs_stats=obs_stats)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 4, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 4, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    ar_loader = DataLoader(
        ar_ds, batch_size=len(ar_ds), shuffle=False,
        collate_fn=collate_episodes, num_workers=0,
    )

    print(
        f"train: {len(train_ds)} pairs | val: {len(val_ds)} pairs | "
        f"test: {len(test_ds)} pairs | AR eval episodes: {len(ar_ds)}  "
        f"(obs_dim={obs_dim}, frame_stack={args.frame_stack}, "
        f"action_dim={action_dim}, input_dim={train_ds.input_dim + action_dim})"
    )

    model = MLPDynamics(
        obs_dim=obs_dim,
        frame_stack=args.frame_stack,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers,
        predict_delta=args.predict_delta,
        activation=args.activation,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_mse = float("inf")
    best_ar_mse_per_step = float("inf")
    cmp_horizon = int(args.horizon)
    spotlight_horizons = tuple(h for h in args.ar_horizons if h <= args.horizon) or (args.horizon,)
    for epoch in range(args.num_epochs):
        t0 = time.time()
        train_mse = _epoch_pass(model, train_loader, optimizer, device, use_action=use_action)
        log: dict[str, float] = {
            "epoch": float(epoch),
            "train/mse": train_mse,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_s": time.time() - t0,
        }

        if (epoch + 1) % args.val_every == 0:
            val_mse = _epoch_pass(model, val_loader, None, device, use_action=use_action)
            log["val/mse"] = val_mse
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                log["val/mse_best"] = best_val_mse

        if (epoch + 1) % args.ar_every == 0:
            ep_obs, ep_act, _lengths = next(iter(ar_loader))
            ar_metrics = _ar_rollout_metrics(
                model, ep_obs, spotlight_horizons, device,
                frame_stack=args.frame_stack,
                episode_actions=ep_act if use_action else None,
            )
            for h, mse in ar_metrics.items():
                log[f"val/ar_mse_h{h}"] = mse
            # Shared supervised-vs-RL comparison metric (mean per-step AR MSE).
            ar_mean = _ar_mean_mse(
                model, ep_obs, cmp_horizon, device,
                frame_stack=args.frame_stack,
                episode_actions=ep_act if use_action else None,
            )
            log["predict/ar_mse_per_step"] = ar_mean
            if not math.isnan(ar_mean) and ar_mean < best_ar_mse_per_step:
                best_ar_mse_per_step = ar_mean

        wandb.log(log, step=epoch)
        msg = f"epoch {epoch+1:3d}/{args.num_epochs}  train/mse={train_mse:.4e}"
        if "val/mse" in log:
            msg += f"  val/mse={log['val/mse']:.4e}"
        if "val/ar_mse_h10" in log:
            msg += f"  ar_mse_h10={log['val/ar_mse_h10']:.4e}"
        print(msg)

    test_mse = _epoch_pass(model, test_loader, None, device, use_action=use_action)

    # Final AR rollout curve on the val split (same episodes, fully-trained model).
    ep_obs, ep_act, _lengths = next(iter(ar_loader))
    # Dense AR curve at every depth 1..horizon.
    final_ar_dense = _ar_rollout_metrics(
        model, ep_obs, tuple(range(1, int(args.horizon) + 1)), device,
        frame_stack=args.frame_stack,
        episode_actions=ep_act if use_action else None,
    )
    # Sparse scalars for run summary widgets.
    final_ar = {h: final_ar_dense.get(h, float("nan")) for h in spotlight_horizons}

    # 1-step MSE as a function of time-index within the episode.
    per_t_mse = _per_step_metrics(
        model, ep_obs, device, frame_stack=args.frame_stack,
        episode_actions=ep_act if use_action else None,
    )

    # Final value of the shared comparison metric on the fully-trained model.
    final_ar_mean = _ar_mean_mse(
        model, ep_obs, cmp_horizon, device,
        frame_stack=args.frame_stack,
        episode_actions=ep_act if use_action else None,
    )
    if not math.isnan(final_ar_mean) and final_ar_mean < best_ar_mse_per_step:
        best_ar_mse_per_step = final_ar_mean

    final_log: dict = {"test/mse": test_mse, "predict/ar_mse_per_step": final_ar_mean}
    for h, mse in final_ar.items():
        final_log[f"final/ar_mse_h{h}"] = mse
    wandb.log(final_log, step=args.num_epochs)

    import matplotlib.pyplot as plt
    rollout_len = min(args.horizon, ep_obs.shape[1] - args.frame_stack)
    truths, preds = _ar_rollout_trajectories(
        model, ep_obs, rollout_len, device,
        frame_stack=args.frame_stack, n_episodes=4,
        episode_actions=ep_act if use_action else None,
    )
    # Same wandb keys as RL prediction env.
    obs_labels = obs_labels_for_env(metadata.get("env_id"), obs_dim)
    figs = plot_rollout_panels(truths, preds, labels=obs_labels)
    err_figs = [
        plot_error_panel(
            truths[b], preds[b],
            title=f"Val episode {b} — |error| per dim (AR rollout)",
            labels=obs_labels,
        )
        for b in range(np.asarray(truths).shape[0])
    ]
    # Jitter metric (shared key with RL eval).
    truths_np = np.asarray(truths)
    preds_np = np.asarray(preds)
    jit_per_dim_eps = [jitter_metric(truths_np[b], preds_np[b])[1]
                       for b in range(truths_np.shape[0])]
    if jit_per_dim_eps:
        # Run-table scalars (not line plots).
        per_dim = np.mean(np.stack(jit_per_dim_eps, axis=0), axis=0)
        wandb.run.summary["predict/jitter"] = float(per_dim.mean())
        for d in range(obs_dim):
            lab = obs_labels[d] if obs_labels is not None and d < len(obs_labels) else f"obs[{d}]"
            wandb.run.summary[f"predict/jitter/{sanitize_key(lab)}"] = float(per_dim[d])
    wandb.log(
        {
            "predict/true_vs_predicted": [
                wandb.Image(fig, caption=f"supervised · val episode {b}")
                for b, fig in enumerate(figs)
            ],
            "predict/error_per_dim": [
                wandb.Image(fig, caption=f"supervised · val episode {b}")
                for b, fig in enumerate(err_figs)
            ],
        },
        step=args.num_epochs,
    )
    for fig in figs + err_figs:
        plt.close(fig)

    wandb.define_metric("ar_curve/horizon")
    wandb.define_metric("ar_curve/mse", step_metric="ar_curve/horizon")
    for h in sorted(final_ar_dense.keys()):
        mse = final_ar_dense[h]
        if math.isnan(mse):
            continue
        wandb.log({"ar_curve/horizon": int(h), "ar_curve/mse": float(mse)})

    wandb.define_metric("per_t_curve/time_index")
    wandb.define_metric("per_t_curve/mse", step_metric="per_t_curve/time_index")
    for t in range(len(per_t_mse)):
        if math.isnan(per_t_mse[t]):
            continue
        wandb.log({"per_t_curve/time_index": int(t), "per_t_curve/mse": float(per_t_mse[t])})

    if wandb.run is not None:
        summary = {"test/mse": test_mse, "val/mse_best": best_val_mse}
        summary.update({f"final/ar_mse_h{h}": mse for h, mse in final_ar.items()})
        summary["predict/best_ar_mse_per_step"] = best_ar_mse_per_step
        wandb.run.summary.update(summary)
    print(f"final test/mse={test_mse:.4e}  best val/mse={best_val_mse:.4e}")

    if args.save_model:
        ckpt = {
            "model": model.state_dict(),
            "args": vars(args),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "metadata": metadata,
        }
        torch.save(ckpt, run_dir / "predictor.pt")
        if wandb.run is not None:
            wandb.save(str(run_dir / "predictor.pt"))
        from rl.checkpoint import record_run_metadata
        record_run_metadata(str(run_dir / "predictor.pt"))
        print(f"saved {run_dir / 'predictor.pt'}")

    wandb.finish()


if __name__ == "__main__":
    main()
