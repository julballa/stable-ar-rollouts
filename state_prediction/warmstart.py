"""Warm-start RL actor from a supervised next-state predictor."""
from __future__ import annotations

import torch
import torch.nn as nn


def load_supervised_mlp(supervised_ckpt: str):
    """Rebuild the supervised ``MLPDynamics`` from a ``predictor.pt`` checkpoint."""
    from state_prediction.models import MLPDynamics

    ckpt = torch.load(supervised_ckpt, map_location="cpu", weights_only=False)
    sa = ckpt.get("args", {}) or {}
    sup = MLPDynamics(
        obs_dim=int(ckpt.get("obs_dim")),
        frame_stack=int(sa.get("frame_stack", 1)),
        action_dim=int(ckpt.get("action_dim", 0)) if sa.get("action_conditioning", False) else 0,
        hidden_dim=int(sa.get("hidden_dim", 256)),
        num_hidden_layers=int(sa.get("num_hidden_layers", 2)),
        predict_delta=bool(sa.get("predict_delta", True)),
        activation=str(sa.get("activation", "silu")),
    )
    sup.load_state_dict(ckpt["model"])
    sup.eval()
    return sup


def copy_supervised_into(target_mlp: nn.Module, supervised_ckpt: str, device) -> None:
    """Copy supervised Linear layers into ``target_mlp``; shapes must match."""
    sup = load_supervised_mlp(supervised_ckpt)
    sup_linears = [m for m in sup.net if isinstance(m, nn.Linear)]
    tgt_linears = [m for m in target_mlp if isinstance(m, nn.Linear)]
    if len(sup_linears) != len(tgt_linears):
        raise ValueError(
            f"architecture mismatch: supervised has {len(sup_linears)} Linear layers, "
            f"actor has {len(tgt_linears)}. Match the actor hidden-dim / num-layers / "
            f"activation to the supervised model's."
        )
    for i, (sl, tl) in enumerate(zip(sup_linears, tgt_linears)):
        if sl.weight.shape != tl.weight.shape:
            raise ValueError(
                f"layer {i} shape mismatch: supervised {tuple(sl.weight.shape)} vs "
                f"actor {tuple(tl.weight.shape)}. Usually the supervised model and the "
                f"RL env disagree on action-conditioning or hidden_dim — make "
                f"--action-conditioning and the actor hidden_dim match."
            )
        tl.weight.data.copy_(sl.weight.data)
        tl.bias.data.copy_(sl.bias.data)
    target_mlp.to(device)
    print(f"warm-start: copied {len(tgt_linears)} layers from {supervised_ckpt}")


def warm_start_actor_from_supervised(actor, supervised_ckpt: str, device) -> None:
    """TD3: copy supervised MLP into ``actor.trunk`` (requires ``squash=False``)."""
    if getattr(actor, "squash", True):
        raise ValueError(
            "warm-start requires a non-squashing actor (the supervised model has no "
            "tanh head). Launch via state_prediction.rl_train (it injects "
            "--no-actor-squash for td3) or pass --no-actor-squash explicitly."
        )
    copy_supervised_into(actor.trunk, supervised_ckpt, device)


def log_warmstart_rollout(policy_fn, device, n_episodes: int = 4) -> None:
    """Right after a warm start (before any RL update), log the policy's AR rollout
    on the val episodes under ``predict/true_vs_predicted`` — the same panel the
    supervised trainer logs — so it can be overlaid against the supervised
    checkpoint in wandb to confirm the warm start reproduced it. ``policy_fn`` maps
    a single obs (np array) to an action (np array); for PPO pass the policy mean.
    Best-effort: never raises into the training loop."""
    import os

    try:
        import wandb
        from state_prediction.prediction_env import StatePredictionEnv
    except ImportError:
        return
    if wandb.run is None:
        return
    dataset_dir = os.environ.get("STATE_PREDICTION_DATASET_DIR")
    if not dataset_dir:
        return
    # Eval-mode viz env: rolls to the full horizon and skips re-logging the env
    # config (split="val" would otherwise clash with the training env's "train").
    prev_eval = os.environ.get("STATE_PREDICTION_EVAL")
    os.environ["STATE_PREDICTION_EVAL"] = "1"
    try:
        viz_env = StatePredictionEnv(dataset_dir=dataset_dir, split="val")
        viz_env.log_reference_rollout(policy_fn, obs_rms=None, n_episodes=n_episodes)
        print("warm-start: logged init AR rollout to wandb (predict/true_vs_predicted)")
    except Exception as e:
        print(f"warm-start rollout viz skipped: {e}")
    finally:
        if prev_eval is None:
            os.environ.pop("STATE_PREDICTION_EVAL", None)
        else:
            os.environ["STATE_PREDICTION_EVAL"] = prev_eval
