"""TD3 (CleanRL-style) for continuous Box action spaces."""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
import wandb

import envs as _envs  # registers FluidFrameTaylorGreen-v0 / StatePrediction-v0


def _make_activation(name: str) -> nn.Module:
    """Activation factory; smooth activations give C¹ Q in action."""
    acts = {"relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU, "elu": nn.ELU}
    key = str(name).lower()
    if key not in acts:
        raise ValueError(f"unknown activation {name!r}; choose from {sorted(acts)}")
    return acts[key]()


@dataclass
class Args:
    exp_name: str = "td3"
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
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    policy_noise: float = 0.2  # std of target-policy smoothing noise (× action_scale)
    exploration_noise: float = 0.1  # std of exploration noise (× action_scale)
    learning_starts: int = 25_000
    policy_frequency: int = 2  # actor + target updates every this many critic steps
    noise_clip: float = 0.5  # target-policy smoothing noise clipped to ±this (× action_scale)
    log_frequency: int = 100
    critic_activation: str = "relu"  # smooth options reduce action jitter

    actor_hidden_dim: int = 256
    actor_num_hidden_layers: int = 2
    actor_activation: str = "relu"
    actor_squash: bool = True
    init_from_supervised: str = ""
    """Warm-start actor trunk from supervised predictor.pt (non-squashing actor)."""

    warmup_with_actor: bool = False
    """Fill replay buffer with actor+noise instead of random actions."""
    actor_warmup_steps: int = 0
    """Freeze actor for first N learning steps (critic warm-up)."""


class ReplayBuffer:
    def __init__(self, capacity, obs_shape, act_shape, device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = np.zeros((self.capacity,) + obs_shape, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity,) + obs_shape, dtype=np.float32)
        self.actions = np.zeros((self.capacity,) + act_shape, dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        i = self.idx
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = done
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        i = np.random.randint(0, self.size, size=batch_size)
        to_t = lambda a: torch.as_tensor(a[i], device=self.device)
        return to_t(self.obs), to_t(self.actions), to_t(self.rewards), to_t(self.next_obs), to_t(self.dones)


class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, activation: str = "relu"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256),
            _make_activation(activation),
            nn.Linear(256, 256),
            _make_activation(activation),
            nn.Linear(256, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


_ACTOR_ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh,
                      "gelu": nn.GELU, "elu": nn.ELU}


class Actor(nn.Module):
    """Configurable deterministic actor; ``squash=False`` for warm-start."""

    def __init__(self, obs_dim, act_dim, action_space, hidden_dim=256,
                 num_hidden_layers=2, activation="relu", squash=True):
        super().__init__()
        act = _ACTOR_ACTIVATIONS[activation]
        layers = [nn.Linear(obs_dim, hidden_dim), act()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), act()]
        layers += [nn.Linear(hidden_dim, act_dim)]
        self.trunk = nn.Sequential(*layers)
        self.squash = bool(squash)
        low = torch.as_tensor(action_space.low, dtype=torch.float32)
        high = torch.as_tensor(action_space.high, dtype=torch.float32)
        self.register_buffer("action_scale", (high - low) / 2.0)
        self.register_buffer("action_bias", (high + low) / 2.0)

    def forward(self, x):
        out = self.trunk(x)
        if self.squash:
            return torch.tanh(out) * self.action_scale + self.action_bias
        return out


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    for p, tp in zip(source.parameters(), target.parameters()):
        tp.data.mul_(1.0 - tau).add_(tau * p.data)


def main():
    args = tyro.cli(Args)

    run_name = f"{args.env_id.replace('/', '_')}__{args.exp_name}__{args.seed}__{int(time.time())}"
    os.makedirs(args.runs_dir, exist_ok=True)
    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        config=vars(args),
        name=run_name,
        id=args.wandb_run_id,
        resume="allow" if args.wandb_run_id else None,
        monitor_gym=True,
        save_code=True,
        dir=args.runs_dir,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    envs = gym.vector.SyncVectorEnv(
        [
            _envs.make_env(
                args.env_id,
                0,
                args.capture_video,
                run_name,
                args.gamma,
                normalize=False,
                runs_dir=args.runs_dir,
            )
        ]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "TD3 requires Box action space"
    envs.single_action_space.seed(args.seed)

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    obs_dim = int(np.prod(obs_shape))
    act_dim = int(np.prod(act_shape))

    actor_kwargs = dict(
        hidden_dim=args.actor_hidden_dim,
        num_hidden_layers=args.actor_num_hidden_layers,
        activation=args.actor_activation,
        squash=args.actor_squash,
    )
    actor = Actor(obs_dim, act_dim, envs.single_action_space, **actor_kwargs).to(device)
    qf1 = QNetwork(obs_dim, act_dim, args.critic_activation).to(device)
    qf2 = QNetwork(obs_dim, act_dim, args.critic_activation).to(device)
    target_actor = Actor(obs_dim, act_dim, envs.single_action_space, **actor_kwargs).to(device)
    qf1_target = QNetwork(obs_dim, act_dim, args.critic_activation).to(device)
    qf2_target = QNetwork(obs_dim, act_dim, args.critic_activation).to(device)
    if args.init_from_supervised:
        from state_prediction.warmstart import warm_start_actor_from_supervised

        warm_start_actor_from_supervised(actor, args.init_from_supervised, device)
        from state_prediction.warmstart import log_warmstart_rollout

        @torch.no_grad()
        def _ws_policy(o):
            return actor(torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)).cpu().numpy().squeeze(0)

        log_warmstart_rollout(_ws_policy, device)  # init-time panel for comparison vs supervised
    target_actor.load_state_dict(actor.state_dict())
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_opt = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.learning_rate)
    actor_opt = optim.Adam(actor.parameters(), lr=args.learning_rate)

    # Per-dim bounds for target-action clamp (StatePrediction Box).
    action_low = torch.as_tensor(envs.single_action_space.low, dtype=torch.float32, device=device)
    action_high = torch.as_tensor(envs.single_action_space.high, dtype=torch.float32, device=device)

    buf = ReplayBuffer(args.buffer_size, obs_shape, act_shape, device)

    from rl.checkpoint import BestCheckpointer, PeriodicCheckpointer, record_run_metadata

    def _build_ckpt() -> dict:
        return {
            "algo": "td3",
            "args": vars(args),
            "actor": actor.state_dict(),
            "qf1": qf1.state_dict(),
            "qf2": qf2.state_dict(),
        }

    best_ckpt = BestCheckpointer(
        ckpt_path=os.path.join(args.runs_dir, run_name, "best.pt"),
        window=args.best_window,
        enabled=args.save_best,
    )
    periodic_ckpt = PeriodicCheckpointer(
        ckpt_dir=os.path.join(args.runs_dir, run_name, "checkpoints"),
        every=args.save_every,
        enabled=args.save_every > 0,
    )

    obs, _ = envs.reset(seed=args.seed)
    start_time = time.time()
    q_loss_val = actor_loss_val = qf1_values_val = qf2_values_val = 0.0

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts and not args.warmup_with_actor:
            action = np.array([envs.single_action_space.sample()])
        else:
            with torch.no_grad():
                a_t = actor(torch.as_tensor(obs, dtype=torch.float32, device=device))
                noise = torch.normal(0, actor.action_scale * args.exploration_noise)
                a_t = (a_t + noise).cpu().numpy()
            action = np.clip(a_t, envs.single_action_space.low, envs.single_action_space.high)

        next_obs, reward, terms, truncs, infos = envs.step(action)

        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    r = float(np.asarray(info["episode"]["r"]).item())
                    l = float(np.asarray(info["episode"]["l"]).item())
                    print(f"global_step={global_step}, episodic_return={r:.2f}")
                    wandb.log(
                        {"charts/episodic_return": r, "charts/episodic_length": l},
                        step=global_step,
                    )
                    if best_ckpt.update(r, _build_ckpt, global_step=global_step):
                        print(f"  new best return (window={args.best_window}): {best_ckpt.best:.2f} -> best.pt")
                        wandb.log({"charts/best_return_mean": best_ckpt.best}, step=global_step)

        if periodic_ckpt.maybe_save(global_step, _build_ckpt):
            print(f"  periodic ckpt @ step {global_step} -> {periodic_ckpt.saved_paths[-1]}")

        real_next_obs = next_obs.copy()
        if "final_observation" in infos:
            for i, fo in enumerate(infos["final_observation"]):
                if fo is not None:
                    real_next_obs[i] = fo
        buf.add(obs[0], action[0], reward[0], real_next_obs[0], terms[0])
        obs = next_obs

        if global_step < args.learning_starts:
            continue

        s, a, r, ns, d = buf.sample(args.batch_size)
        with torch.no_grad():
            # Target policy smoothing + twin-critic min.
            clipped_noise = (
                torch.randn_like(a) * args.policy_noise
            ).clamp(-args.noise_clip, args.noise_clip) * target_actor.action_scale
            next_actions = target_actor(ns) + clipped_noise
            next_actions = torch.min(torch.max(next_actions, action_low), action_high)
            q1_next = qf1_target(ns, next_actions).view(-1)
            q2_next = qf2_target(ns, next_actions).view(-1)
            q_next = torch.min(q1_next, q2_next)
            target = r + (1.0 - d) * args.gamma * q_next

        q1_values = qf1(s, a).view(-1)
        q2_values = qf2(s, a).view(-1)
        q_loss = F.mse_loss(q1_values, target) + F.mse_loss(q2_values, target)
        q_opt.zero_grad()
        q_loss.backward()
        q_opt.step()
        q_loss_val = q_loss.item()
        qf1_values_val = q1_values.mean().item()
        qf2_values_val = q2_values.mean().item()

        if global_step % args.policy_frequency == 0:
            if global_step >= args.learning_starts + args.actor_warmup_steps:
                actor_loss = -qf1(s, actor(s)).mean()
                actor_opt.zero_grad()
                actor_loss.backward()
                actor_opt.step()
                actor_loss_val = actor_loss.item()

            soft_update(target_actor, actor, args.tau)
            soft_update(qf1_target, qf1, args.tau)
            soft_update(qf2_target, qf2, args.tau)

        if global_step % args.log_frequency == 0:
            sps = int(global_step / (time.time() - start_time + 1e-9))
            wandb.log(
                {
                    "losses/qf_loss": q_loss_val,
                    "losses/qf1_values": qf1_values_val,
                    "losses/qf2_values": qf2_values_val,
                    "losses/actor_loss": actor_loss_val,
                    "charts/SPS": sps,
                },
                step=global_step,
            )

    ckpt_path = os.path.join(args.runs_dir, run_name, "agent.pt")
    if args.save_model or args.eval_episodes > 0:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(
            {
                "algo": "td3",
                "args": vars(args),
                "actor": actor.state_dict(),
                "qf1": qf1.state_dict(),
                "qf2": qf2.state_dict(),
            },
            ckpt_path,
        )
        wandb.save(ckpt_path)
        record_run_metadata(ckpt_path)
        print(f"checkpoint saved to {ckpt_path}")

    if args.eval_episodes > 0:
        import eval as _eval_mod

        eval_metrics = _eval_mod.evaluate_checkpoint(
            ckpt_path,
            eval_episodes=args.eval_episodes,
            seed=args.seed,
            runs_dir=args.runs_dir,
            run_name=run_name,
            device=device,
            wandb_log_step=global_step,
        )
        if eval_metrics:
            print(
                f"eval (from {ckpt_path}): return={eval_metrics['eval/episodic_return_mean']:.2f} "
                f"± {eval_metrics['eval/episodic_return_std']:.2f} "
                f"over {int(eval_metrics['eval/num_episodes'])} eps"
            )

    envs.close()
    wandb.finish()


if __name__ == "__main__":
    main()
