"""SAC (CleanRL-style) for continuous Box action spaces."""

from __future__ import annotations

import math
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

import envs as _envs  # registers FluidFrameTaylorGreen-v0 (unused here, but harmless)


@dataclass
class Args:
    exp_name: str = "sac"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    wandb_project: str = "stable-ar-rollouts"
    wandb_entity: str | None = None
    wandb_mode: str = "online"
    wandb_run_id: str | None = None
    capture_video: bool = False
    save_model: bool = True  # write <runs_dir>/<run_name>/agent.pt
    save_best: bool = True  # also write best.pt whenever rolling-mean return improves
    best_window: int = 100  # rolling-window length (episodes) for the best-return mean
    save_every: int = 0  # if > 0, save runs/<run>/checkpoints/ckpt_step_*.pt every this many env steps
    runs_dir: str = "runs"  # where wandb / videos / checkpoints go
    eval_episodes: int = 10  # post-train eval episodes (0 = skip); reloads from saved agent.pt

    env_id: str = "dm_control/cartpole-swingup-v0"
    total_timesteps: int = 1_000_000
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 5_000
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_frequency: int = 2
    target_network_frequency: int = 1
    alpha: float = 0.2  # fixed entropy coefficient when --no-autotune
    autotune: bool = True
    autotune_init_alpha: float = 1.0  # when autotune: log_alpha starts at log(this); default 1.0 matches old torch.zeros init
    log_std_min: float = -5.0  # lower bound on policy log std after tanh map
    log_std_max: float = 2.0  # upper bound on policy log std after tanh map
    log_frequency: int = 100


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


class SoftQ(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


class Actor(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        action_space,
        *,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.mu = nn.Linear(256, act_dim)
        self.log_std = nn.Linear(256, act_dim)
        # tanh-squash to [low, high]
        low = torch.as_tensor(action_space.low, dtype=torch.float32)
        high = torch.as_tensor(action_space.high, dtype=torch.float32)
        self.register_buffer("action_scale", (high - low) / 2.0)
        self.register_buffer("action_bias", (high + low) / 2.0)

    def forward(self, x):
        h = self.trunk(x)
        mu = self.mu(h)
        log_std = torch.tanh(self.log_std(h))
        lo, hi = self.log_std_min, self.log_std_max
        log_std = lo + 0.5 * (hi - lo) * (log_std + 1)
        return mu, log_std

    def sample(self, x):
        mu, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        # tanh squash correction
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)
        mean = torch.tanh(mu) * self.action_scale + self.action_bias
        return action, log_prob, mean


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    for p, tp in zip(source.parameters(), target.parameters()):
        tp.data.mul_(1.0 - tau).add_(tau * p.data)


def main():
    args = tyro.cli(Args)
    if args.log_std_min >= args.log_std_max:
        raise ValueError(f"log_std_min ({args.log_std_min}) must be < log_std_max ({args.log_std_max})")
    if args.autotune and args.autotune_init_alpha <= 0:
        raise ValueError("autotune_init_alpha must be > 0 when autotune is True")
    if not args.autotune and args.alpha <= 0:
        raise ValueError("alpha must be > 0 when autotune is False")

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
        [_envs.make_env(
            args.env_id,
            0,
            args.capture_video,
            run_name,
            args.gamma,
            normalize=False,
            runs_dir=args.runs_dir,
        )]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "SAC requires Box action space"
    envs.single_action_space.seed(args.seed)

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    obs_dim = int(np.prod(obs_shape))
    act_dim = int(np.prod(act_shape))

    actor = Actor(
        obs_dim,
        act_dim,
        envs.single_action_space,
        log_std_min=args.log_std_min,
        log_std_max=args.log_std_max,
    ).to(device)
    qf1, qf2 = SoftQ(obs_dim, act_dim).to(device), SoftQ(obs_dim, act_dim).to(device)
    qf1_t, qf2_t = SoftQ(obs_dim, act_dim).to(device), SoftQ(obs_dim, act_dim).to(device)
    qf1_t.load_state_dict(qf1.state_dict())
    qf2_t.load_state_dict(qf2.state_dict())

    q_opt = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    a_opt = optim.Adam(actor.parameters(), lr=args.policy_lr)

    if args.autotune:
        target_entropy = -float(act_dim)
        log_alpha = torch.tensor(
            [math.log(args.autotune_init_alpha)],
            dtype=torch.float32,
            requires_grad=True,
            device=device,
        )
        alpha = log_alpha.exp().item()
        alpha_opt = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        alpha = args.alpha

    buf = ReplayBuffer(args.buffer_size, obs_shape, act_shape, device)

    from rl.checkpoint import BestCheckpointer, PeriodicCheckpointer, record_run_metadata

    def _build_ckpt() -> dict:
        return {
            "algo": "sac",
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
    q_loss_val = actor_loss_val = alpha_loss_val = 0.0

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts:
            action = np.array([envs.single_action_space.sample()])
        else:
            with torch.no_grad():
                a_t, _, _ = actor.sample(torch.as_tensor(obs, dtype=torch.float32, device=device))
            action = a_t.cpu().numpy()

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

        # Use final_observation for replay next_obs (SyncVectorEnv auto-resets).
        real_next_obs = next_obs.copy()
        if "final_observation" in infos:
            for i, fo in enumerate(infos["final_observation"]):
                if fo is not None:
                    real_next_obs[i] = fo
        # done = termination only, not truncation
        buf.add(obs[0], action[0], reward[0], real_next_obs[0], terms[0])
        obs = next_obs

        if global_step < args.learning_starts:
            continue

        s, a, r, ns, d = buf.sample(args.batch_size)
        with torch.no_grad():
            na, na_logp, _ = actor.sample(ns)
            min_q_t = torch.min(qf1_t(ns, na), qf2_t(ns, na)) - alpha * na_logp
            target = r.unsqueeze(-1) + (1.0 - d.unsqueeze(-1)) * args.gamma * min_q_t

        q1, q2 = qf1(s, a), qf2(s, a)
        q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        q_opt.zero_grad()
        q_loss.backward()
        q_opt.step()
        q_loss_val = q_loss.item()

        if global_step % args.policy_frequency == 0:
            # delayed policy update
            for _ in range(args.policy_frequency):
                pi, log_pi, _ = actor.sample(s)
                min_q_pi = torch.min(qf1(s, pi), qf2(s, pi))
                actor_loss = (alpha * log_pi - min_q_pi).mean()
                a_opt.zero_grad()
                actor_loss.backward()
                a_opt.step()
                actor_loss_val = actor_loss.item()

                if args.autotune:
                    with torch.no_grad():
                        _, lp, _ = actor.sample(s)
                    alpha_loss = (-log_alpha.exp() * (lp + target_entropy)).mean()
                    alpha_opt.zero_grad()
                    alpha_loss.backward()
                    alpha_opt.step()
                    alpha = log_alpha.exp().item()
                    alpha_loss_val = alpha_loss.item()

        if global_step % args.target_network_frequency == 0:
            soft_update(qf1_t, qf1, args.tau)
            soft_update(qf2_t, qf2, args.tau)

        if global_step % args.log_frequency == 0:
            sps = int(global_step / (time.time() - start_time + 1e-9))
            wandb.log(
                {
                    "losses/q_loss": q_loss_val / 2.0,
                    "losses/actor_loss": actor_loss_val,
                    "losses/alpha": alpha,
                    "losses/alpha_loss": alpha_loss_val,
                    "charts/SPS": sps,
                },
                step=global_step,
            )

    ckpt_path = os.path.join(args.runs_dir, run_name, "agent.pt")
    if args.save_model or args.eval_episodes > 0:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(
            {
                "algo": "sac",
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
