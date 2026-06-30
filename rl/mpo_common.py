"""Shared MPO / DMPO building blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_MPO_FLOAT_EPSILON = 1e-8
_MIN_LOG_TEMPERATURE = -18.0
_MIN_LOG_ALPHA = -18.0


@dataclass
class MPOTrainConfig:
    gamma: float
    n_step: int
    epsilon_non_parametric: float
    epsilon_parametric_mu: float
    epsilon_parametric_sigma: float
    epsilon_penalty: float
    action_sampling_number: int
    policy_init_scale: float
    policy_min_scale: float
    vmax_values: float = 1600.0
    categorical_num_bins: int = 51


class TDNSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor
    rewards: torch.Tensor
    bootstrapped_discounts: torch.Tensor


class TDNReplayBuffer:
    """TD(n) replay buffer with bootstrapped_discount and timeout handling."""

    def __init__(self, capacity: int, obs_shape, act_shape, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = np.zeros((self.capacity,) + obs_shape, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity,) + obs_shape, dtype=np.float32)
        self.actions = np.zeros((self.capacity,) + act_shape, dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.timeouts = np.zeros(self.capacity, dtype=np.float32)
        self.bootstrapped_discounts = np.zeros(self.capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done: bool,
        bootstrapped_discount: float,
        *,
        timeout: bool = False,
    ):
        i = self.idx
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self.timeouts[i] = float(timeout)
        self.bootstrapped_discounts[i] = bootstrapped_discount
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> TDNSamples:
        idx = np.random.randint(0, self.size, size=batch_size)
        eff_done = self.dones[idx] * (1.0 - self.timeouts[idx])
        to_t = lambda a: torch.as_tensor(a, device=self.device)
        return TDNSamples(
            to_t(self.obs[idx]),
            to_t(self.actions[idx]),
            to_t(self.next_obs[idx]),
            to_t(eff_done),
            to_t(self.rewards[idx]),
            to_t(self.bootstrapped_discounts[idx]),
        )


def layer_init(layer, std=np.sqrt(2), bias_const=0.0, *, variance_scaling: bool = False):
    if variance_scaling:
        std = torch.sqrt(torch.tensor(std) / torch.tensor(layer.weight.shape[1], dtype=torch.float32))
        std = std / torch.tensor(0.87962566103423978)
    nn.init.trunc_normal_(layer.weight, std=float(std))
    nn.init.constant_(layer.bias, bias_const)
    return layer


def uniform_scaling_layer_init(layer, bias_const=0.0, scale=0.333):
    max_val = float(np.sqrt(3.0 / layer.weight.shape[1]) * scale)
    nn.init.uniform_(layer.weight, -max_val, max_val)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, *, policy_init_scale: float, policy_min_scale: float):
        super().__init__()
        self.policy_init_scale = policy_init_scale
        self.policy_min_scale = policy_min_scale
        self.linear_1 = uniform_scaling_layer_init(nn.Linear(obs_dim, 256))
        self.layer_norm = nn.LayerNorm(256)
        self.linear_2 = uniform_scaling_layer_init(nn.Linear(256, 256))
        self.linear_3 = uniform_scaling_layer_init(nn.Linear(256, 256))
        self._loc_layer = layer_init(nn.Linear(256, act_dim), std=1e-4, variance_scaling=True)
        self._scale_layer = layer_init(nn.Linear(256, act_dim), std=1e-4, variance_scaling=True)

    def forward(self, x: torch.Tensor):
        h = self.linear_1(x)
        h = torch.tanh(self.layer_norm(h))
        h = F.elu(self.linear_2(h))
        h = F.elu(self.linear_3(h))
        loc = self._loc_layer(h)
        scale = F.softplus(self._scale_layer(h))
        scale = scale * (self.policy_init_scale / F.softplus(torch.zeros(1, device=x.device)))
        scale = scale + self.policy_min_scale
        return loc, scale


class QNetworkScalar(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.value_linear_1 = uniform_scaling_layer_init(nn.Linear(obs_dim + act_dim, 256))
        self.layer_norm = nn.LayerNorm(256)
        self.value_linear_2 = uniform_scaling_layer_init(nn.Linear(256, 256))
        self.value_linear_3 = uniform_scaling_layer_init(nn.Linear(256, 256))
        self.value_linear_4 = layer_init(nn.Linear(256, 1), std=0.01)

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        x = torch.cat([x, a], dim=-1)
        h = self.value_linear_1(x)
        h = torch.tanh(self.layer_norm(h))
        h = F.elu(self.value_linear_2(h))
        h = F.elu(self.value_linear_3(h))
        return self.value_linear_4(h)


class QNetworkDistributional(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, num_bins: int):
        super().__init__()
        self.value_linear_1 = uniform_scaling_layer_init(nn.Linear(obs_dim + act_dim, 256))
        self.layer_norm = nn.LayerNorm(256)
        self.value_linear_2 = uniform_scaling_layer_init(nn.Linear(256, 256))
        self.value_linear_3 = uniform_scaling_layer_init(nn.Linear(256, 256))
        self.value_linear_4 = layer_init(nn.Linear(256, num_bins), std=1e-5, variance_scaling=True)

    def forward(self, x: torch.Tensor, a: torch.Tensor):
        x = torch.cat([x, a], dim=-1)
        h = self.value_linear_1(x)
        h = torch.tanh(self.layer_norm(h))
        h = F.elu(self.value_linear_2(h))
        h = F.elu(self.value_linear_3(h))
        return self.value_linear_4(h)


def clip_actions(actions: np.ndarray, action_space: gym.spaces.Box) -> np.ndarray:
    return np.clip(actions, action_space.low, action_space.high)


def _obs_batch(obs: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.as_tensor(obs, dtype=torch.float32, device=device)
    return x.unsqueeze(0) if x.dim() == 1 else x


def sample_env_action(
    actor: Actor,
    obs: np.ndarray,
    device: torch.device,
    action_space: gym.spaces.Box,
) -> np.ndarray:
    with torch.no_grad():
        obs_t = _obs_batch(obs, device)
        loc, scale = actor(obs_t)
        dist = torch.distributions.MultivariateNormal(loc=loc, scale_tril=torch.diag_embed(scale))
        action = dist.sample().cpu().numpy()
    if action.ndim > 1:
        action = action[0]
    return clip_actions(action, action_space)


def mean_env_action(
    actor: Actor,
    obs: np.ndarray,
    device: torch.device,
    action_space: gym.spaces.Box,
) -> np.ndarray:
    with torch.no_grad():
        obs_t = _obs_batch(obs, device)
        loc, _ = actor(obs_t)
        action = loc.cpu().numpy()
    if action.ndim > 1:
        action = action[0]
    return clip_actions(action, action_space)


class NStepRollout:
    """Maintains n-step rolling buffers and flushes transitions into the replay buffer."""

    def __init__(self, n_step: int, gamma: float, obs_shape, act_shape):
        self.n_step = int(n_step)
        self.gammas = gamma ** np.arange(self.n_step, dtype=np.float64)
        self.obs_buf = np.zeros((self.n_step,) + obs_shape, dtype=np.float32)
        self.act_buf = np.zeros((self.n_step,) + act_shape, dtype=np.float32)
        self.rew_buf = np.zeros((self.n_step,), dtype=np.float32)
        self.steps_since_done = 0

    def reset(self):
        self.obs_buf.fill(0)
        self.act_buf.fill(0)
        self.rew_buf.fill(0)
        self.steps_since_done = 0

    def _add_transition(
        self,
        rb: TDNReplayBuffer,
        obs,
        action,
        reward: float,
        next_obs,
        done: bool,
        bootstrapped_discount: float,
        *,
        timeout: bool,
    ):
        rb.add(
            obs,
            action,
            reward,
            next_obs,
            done,
            bootstrapped_discount,
            timeout=timeout,
        )

    def on_step(
        self,
        rb: TDNReplayBuffer,
        obs,
        action,
        reward: float,
        real_next_obs,
        *,
        terminated: bool,
        truncated: bool,
    ) -> bool:
        """Push one env step; return True if the episode ended."""
        done = bool(terminated or truncated)
        timeout = bool(truncated and not terminated)

        self.obs_buf = np.concatenate([self.obs_buf[1:], np.asarray(obs, dtype=np.float32)[None]], axis=0)
        self.act_buf = np.concatenate([self.act_buf[1:], np.asarray(action, dtype=np.float32)[None]], axis=0)
        self.rew_buf = np.concatenate([self.rew_buf[1:], np.asarray([reward], dtype=np.float32)], axis=0)

        if self.steps_since_done >= self.n_step - 1:
            n_step_reward = float((self.rew_buf * self.gammas).sum())
            self._add_transition(
                rb,
                self.obs_buf[0],
                self.act_buf[0],
                n_step_reward,
                real_next_obs,
                done,
                float(self.n_step),
                timeout=timeout,
            )
        else:
            idx = self.n_step - 1 - self.steps_since_done
            n_step_reward = float(
                (self.rew_buf[idx:] * self.gammas[: self.steps_since_done + 1]).sum()
            )
            self._add_transition(
                rb,
                self.obs_buf[idx],
                self.act_buf[idx],
                n_step_reward,
                real_next_obs,
                done,
                float(self.steps_since_done + 1),
                timeout=timeout,
            )

        self.steps_since_done += 1
        if not done:
            return False

        if self.steps_since_done >= self.n_step - 1:
            for i in range(1, self.n_step):
                n_step_reward = float((self.rew_buf[i:] * self.gammas[: self.n_step - i]).sum())
                self._add_transition(
                    rb,
                    self.obs_buf[i],
                    self.act_buf[i],
                    n_step_reward,
                    real_next_obs,
                    done,
                    float(self.n_step - i),
                    timeout=timeout,
                )
        else:
            # Partial n-step buffer at episode end.
            for i in range(self.steps_since_done):
                buf_idx = self.n_step - self.steps_since_done + i
                n_step_reward = float(
                    (self.rew_buf[buf_idx:] * self.gammas[: self.steps_since_done - i]).sum()
                )
                self._add_transition(
                    rb,
                    self.obs_buf[buf_idx],
                    self.act_buf[buf_idx],
                    n_step_reward,
                    real_next_obs,
                    done,
                    float(self.steps_since_done - i),
                    timeout=timeout,
                )

        self.reset()
        return True


def _action_penalty_cost(target_sampl_actions: torch.Tensor, action_low: torch.Tensor, action_high: torch.Tensor):
    clipped = torch.clamp(target_sampl_actions, action_low, action_high)
    diff = target_sampl_actions - clipped
    return -torch.linalg.norm(diff, dim=-1)


def mpo_policy_and_dual_update(
    *,
    actor: Actor,
    target_actor: Actor,
    target_qf: nn.Module,
    actor_optimizer: torch.optim.Optimizer,
    dual_optimizer: torch.optim.Optimizer,
    log_eta: torch.Tensor,
    log_alpha_mean: torch.Tensor,
    log_alpha_stddev: torch.Tensor,
    log_penalty_temperature: torch.Tensor,
    data: TDNSamples,
    cfg: MPOTrainConfig,
    device: torch.device,
    distributional: bool,
    rd_var_support: torch.Tensor | None,
    action_low: torch.Tensor,
    action_high: torch.Tensor,
) -> dict[str, float]:
    """MPO phases 2–3: non-parametric policy improvement + parametric regression + dual vars."""
    eta = F.softplus(log_eta) + _MPO_FLOAT_EPSILON
    stacked_obs = torch.cat([data.observations, data.next_observations], dim=0)

    with torch.no_grad():
        target_mean, target_std = target_actor(stacked_obs)
        target_pred_distribution = torch.distributions.MultivariateNormal(
            loc=target_mean, scale_tril=torch.diag_embed(target_std)
        )
        target_per_dim = torch.distributions.Independent(
            torch.distributions.Normal(loc=target_mean, scale=target_std),
            reinterpreted_batch_ndims=1,
        )
        target_sampl_actions = target_pred_distribution.sample((cfg.action_sampling_number,))

        completed_states = stacked_obs.repeat(cfg.action_sampling_number, 1, 1)
        q_logits = target_qf(completed_states, target_sampl_actions)

        if distributional:
            assert rd_var_support is not None
            pmfs = F.softmax(q_logits, dim=-1)
            q_vals = (pmfs * rd_var_support).sum(-1)
        else:
            q_vals = q_logits.squeeze(-1)

    impr_distr = F.softmax(q_vals / eta.detach(), dim=0)
    q_logsumexp = torch.logsumexp(q_vals / eta, dim=0)
    log_num_actions = torch.log(torch.tensor(float(cfg.action_sampling_number), device=device))
    loss_eta = eta * (cfg.epsilon_non_parametric + q_logsumexp.mean() - log_num_actions)

    penalty_temperature = F.softplus(log_penalty_temperature) + _MPO_FLOAT_EPSILON
    cost_oob = _action_penalty_cost(target_sampl_actions, action_low, action_high)
    penalty_impr_distr = F.softmax(cost_oob / penalty_temperature.detach(), dim=0)
    penalty_logsumexp = torch.logsumexp(cost_oob / penalty_temperature, dim=0)
    loss_penalty = penalty_temperature * (
        cfg.epsilon_penalty + penalty_logsumexp.mean() - log_num_actions
    )
    impr_distr = impr_distr + penalty_impr_distr
    loss_eta = loss_eta + loss_penalty

    alpha_mean = F.softplus(log_alpha_mean) + _MPO_FLOAT_EPSILON
    alpha_stddev = torch.logaddexp(log_alpha_stddev, torch.zeros(1, device=device)) + _MPO_FLOAT_EPSILON

    online_mean, online_std = actor(stacked_obs)

    online_mean_dist = torch.distributions.Independent(
        torch.distributions.Normal(loc=online_mean, scale=target_std),
        reinterpreted_batch_ndims=1,
    )
    log_probs_mean = online_mean_dist.log_prob(target_sampl_actions)
    loss_pg_mean = (-(log_probs_mean * impr_distr).sum(0)).mean()

    kl_mean = torch.distributions.kl.kl_divergence(target_per_dim.base_dist, online_mean_dist.base_dist)
    loss_kl_mean = (alpha_mean.detach() * kl_mean).sum(dim=1).mean()
    loss_alpha_mean = (alpha_mean * (cfg.epsilon_parametric_mu - kl_mean.detach())).sum(dim=1).mean()

    online_std_dist = torch.distributions.Independent(
        torch.distributions.Normal(loc=target_mean, scale=online_std),
        reinterpreted_batch_ndims=1,
    )
    log_probs_std = online_std_dist.log_prob(target_sampl_actions)
    loss_pg_std = (-(log_probs_std * impr_distr).sum(0)).mean()

    kl_std = torch.distributions.kl.kl_divergence(target_per_dim.base_dist, online_std_dist.base_dist)
    loss_kl_std = (alpha_stddev.detach() * kl_std).sum(dim=1).mean()
    loss_alpha_std = (alpha_stddev * (cfg.epsilon_parametric_sigma - kl_std.detach())).sum(dim=1).mean()

    actor_loss = loss_pg_mean + loss_pg_std + loss_kl_mean + loss_kl_std
    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()

    dual_loss = loss_alpha_mean + loss_alpha_std + loss_eta
    dual_optimizer.zero_grad()
    dual_loss.backward()
    dual_optimizer.step()

    log_eta.data.clamp_(min=_MIN_LOG_TEMPERATURE)
    log_alpha_mean.data.clamp_(min=_MIN_LOG_ALPHA)
    log_alpha_stddev.data.clamp_(min=_MIN_LOG_ALPHA)

    return {
        "losses/actor_loss": float(actor_loss.item()),
        "losses/dual_loss": float(dual_loss.item()),
        "losses/loss_eta": float(loss_eta.item()),
        "losses/loss_alpha": float((loss_alpha_mean + loss_alpha_std).item()),
        "policy/pi_stddev_min": float(online_std.min(dim=1).values.mean().item()),
        "policy/pi_stddev_max": float(online_std.max(dim=1).values.mean().item()),
    }


def scalar_critic_loss(
    qf: QNetworkScalar,
    target_qf: QNetworkScalar,
    target_actor: Actor,
    data: TDNSamples,
    cfg: MPOTrainConfig,
) -> tuple[torch.Tensor, float]:
    with torch.no_grad():
        t_mean, t_std = target_actor(data.next_observations)
        dist = torch.distributions.MultivariateNormal(loc=t_mean, scale_tril=torch.diag_embed(t_std))
        sampled = dist.sample((cfg.action_sampling_number,))
        completed = data.next_observations.repeat(cfg.action_sampling_number, 1, 1)
        target_q = target_qf(completed, sampled).squeeze(-1).mean(0)
        bootstrap = (1.0 - data.dones) * (cfg.gamma ** data.bootstrapped_discounts)
        td_target = data.rewards + bootstrap * target_q

    old_q = qf(data.observations, data.actions).squeeze(-1)
    loss = 0.5 * torch.square(td_target - old_q).mean()
    return loss, float(old_q.mean().item())


def distributional_critic_loss(
    qf: QNetworkDistributional,
    target_qf: QNetworkDistributional,
    target_actor: Actor,
    data: TDNSamples,
    cfg: MPOTrainConfig,
    rd_var_support: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    v_max = cfg.vmax_values
    v_min = -v_max
    delta_z = rd_var_support[1] - rd_var_support[0]

    with torch.no_grad():
        t_mean, t_std = target_actor(data.next_observations)
        dist = torch.distributions.MultivariateNormal(loc=t_mean, scale_tril=torch.diag_embed(t_std))
        sampled = dist.sample((cfg.action_sampling_number,))
        completed = data.next_observations.repeat(cfg.action_sampling_number, 1, 1)
        logits = target_qf(completed, sampled)
        next_pmfs = F.softmax(logits, dim=-1).unsqueeze(-2)

        tz_hat = data.rewards.unsqueeze(-1) + (cfg.gamma ** data.bootstrapped_discounts.unsqueeze(-1)) * rd_var_support * (
            1.0 - data.dones.unsqueeze(-1)
        )
        tz_clipped = tz_hat.clamp(v_min, v_max).unsqueeze(-2)
        z = rd_var_support.unsqueeze(0).unsqueeze(-1)
        abs_diff = torch.abs(tz_clipped - z).unsqueeze(0)
        target_pmfs = torch.clip(1.0 - abs_diff / delta_z, 0.0, 1.0) * next_pmfs
        target_pmfs = target_pmfs.sum(dim=-1).mean(0)

    old_logits = qf(data.observations, data.actions)
    old_log = F.log_softmax(old_logits, dim=1)
    old_pmfs = F.softmax(old_logits, dim=1)
    old_q = (old_pmfs * rd_var_support).sum(1)
    loss = (-(target_pmfs * old_log).sum(-1)).mean()
    return loss, float(old_q.mean().item())


def train(
    args,
    *,
    distributional: bool,
    algo_name: str,
    _envs_module,
    wandb_module,
) -> None:
    """Full training loop for MPO (scalar Q) or DMPO (distributional Q)."""
    import os
    import random
    import time

    import gymnasium as gym
    import torch.optim as optim

    run_name = f"{args.env_id.replace('/', '_')}__{args.exp_name}__{args.seed}__{int(time.time())}"
    os.makedirs(args.runs_dir, exist_ok=True)
    wandb_module.init(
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
            _envs_module.make_env(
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
    assert isinstance(envs.single_action_space, gym.spaces.Box), f"{algo_name} requires Box action space"
    envs.single_action_space.seed(args.seed)

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    obs_dim = int(np.prod(obs_shape))
    act_dim = int(np.prod(act_shape))
    act_space = envs.single_action_space

    cfg = MPOTrainConfig(
        gamma=args.gamma,
        n_step=args.n_step,
        epsilon_non_parametric=args.epsilon_non_parametric,
        epsilon_parametric_mu=args.epsilon_parametric_mu,
        epsilon_parametric_sigma=args.epsilon_parametric_sigma,
        epsilon_penalty=args.epsilon_penalty,
        action_sampling_number=args.action_sampling_number,
        policy_init_scale=args.policy_init_scale,
        policy_min_scale=args.policy_min_scale,
        vmax_values=args.vmax_values,
        categorical_num_bins=args.categorical_num_bins,
    )

    actor = Actor(obs_dim, act_dim, policy_init_scale=cfg.policy_init_scale, policy_min_scale=cfg.policy_min_scale).to(device)
    target_actor = Actor(obs_dim, act_dim, policy_init_scale=cfg.policy_init_scale, policy_min_scale=cfg.policy_min_scale).to(device)
    target_actor.load_state_dict(actor.state_dict())
    env_actor = Actor(obs_dim, act_dim, policy_init_scale=cfg.policy_init_scale, policy_min_scale=cfg.policy_min_scale).to(device)
    env_actor.load_state_dict(target_actor.state_dict())

    if distributional:
        qf = QNetworkDistributional(obs_dim, act_dim, cfg.categorical_num_bins).to(device)
        target_qf = QNetworkDistributional(obs_dim, act_dim, cfg.categorical_num_bins).to(device)
        rd_var_support = torch.linspace(-cfg.vmax_values, cfg.vmax_values, cfg.categorical_num_bins, device=device)
    else:
        qf = QNetworkScalar(obs_dim, act_dim).to(device)
        target_qf = QNetworkScalar(obs_dim, act_dim).to(device)
        rd_var_support = None
    target_qf.load_state_dict(qf.state_dict())

    log_eta = torch.tensor([10.0], requires_grad=True, device=device)
    log_alpha_mean = torch.tensor([10.0] * act_dim, requires_grad=True, device=device)
    log_alpha_stddev = torch.tensor([1000.0] * act_dim, requires_grad=True, device=device)
    log_penalty_temperature = torch.tensor([10.0], requires_grad=True, device=device)

    action_low = torch.as_tensor(act_space.low, dtype=torch.float32, device=device)
    action_high = torch.as_tensor(act_space.high, dtype=torch.float32, device=device)

    actor_optimizer = optim.Adam(actor.parameters(), lr=args.policy_q_lr)
    critic_optimizer = optim.Adam(qf.parameters(), lr=args.policy_q_lr)
    dual_optimizer = optim.Adam(
        [log_eta, log_alpha_mean, log_alpha_stddev, log_penalty_temperature],
        lr=args.dual_lr,
    )

    rb = TDNReplayBuffer(args.buffer_size, obs_shape, act_shape, device)
    rollout = NStepRollout(cfg.n_step, cfg.gamma, obs_shape, act_shape)

    from rl.checkpoint import BestCheckpointer, PeriodicCheckpointer, record_run_metadata

    def _build_mpo_ckpt() -> dict:
        return {
            "algo": algo_name,
            "args": vars(args),
            "actor": actor.state_dict(),
            "qf": qf.state_dict(),
            "policy_init_scale": cfg.policy_init_scale,
            "policy_min_scale": cfg.policy_min_scale,
        }

    best_ckpt = BestCheckpointer(
        ckpt_path=os.path.join(args.runs_dir, run_name, "best.pt"),
        window=getattr(args, "best_window", 100),
        enabled=getattr(args, "save_best", True),
    )
    periodic_ckpt = PeriodicCheckpointer(
        ckpt_dir=os.path.join(args.runs_dir, run_name, "checkpoints"),
        every=getattr(args, "save_every", 0),
        enabled=getattr(args, "save_every", 0) > 0,
    )

    obs, _ = envs.reset(seed=args.seed)
    start_time = time.time()
    sgd_steps = 0
    q_loss_val = q_val = 0.0
    policy_metrics: dict[str, float] = {}

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts:
            action = np.array([act_space.sample()])
        else:
            if global_step % args.variable_update_period == 0:
                env_actor.load_state_dict(target_actor.state_dict())
            action = np.array([sample_env_action(env_actor, obs[0], device, act_space)])

        next_obs, reward, terms, truncs, infos = envs.step(action)
        terminated = bool(terms[0])
        truncated = bool(truncs[0])

        real_next_obs = next_obs.copy()
        if "final_observation" in infos:
            for i, fo in enumerate(infos["final_observation"]):
                if fo is not None:
                    real_next_obs[i] = fo

        rollout.on_step(
            rb,
            obs[0],
            action[0],
            float(reward[0]),
            real_next_obs[0],
            terminated=terminated,
            truncated=truncated,
        )
        obs = next_obs

        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    r = float(np.asarray(info["episode"]["r"]).item())
                    l = float(np.asarray(info["episode"]["l"]).item())
                    print(f"global_step={global_step}, episodic_return={r:.2f}")
                    wandb_module.log(
                        {"charts/episodic_return": r, "charts/episodic_length": l},
                        step=global_step,
                    )
                    if best_ckpt.update(r, _build_mpo_ckpt, global_step=global_step):
                        print(f"  new best return (window={best_ckpt.window}): {best_ckpt.best:.2f} -> best.pt")
                        wandb_module.log({"charts/best_return_mean": best_ckpt.best}, step=global_step)

        if periodic_ckpt.maybe_save(global_step, _build_mpo_ckpt):
            print(f"  periodic ckpt @ step {global_step} -> {periodic_ckpt.saved_paths[-1]}")

        if global_step < args.learning_starts or global_step % args.train_frequency != 0:
            continue
        if rb.size < args.batch_size:
            continue

        data = rb.sample(args.batch_size)

        if distributional:
            q_loss, q_val = distributional_critic_loss(qf, target_qf, target_actor, data, cfg, rd_var_support)
        else:
            q_loss, q_val = scalar_critic_loss(qf, target_qf, target_actor, data, cfg)

        critic_optimizer.zero_grad()
        q_loss.backward()
        critic_optimizer.step()
        q_loss_val = float(q_loss.item())

        policy_metrics = mpo_policy_and_dual_update(
            actor=actor,
            target_actor=target_actor,
            target_qf=target_qf,
            actor_optimizer=actor_optimizer,
            dual_optimizer=dual_optimizer,
            log_eta=log_eta,
            log_alpha_mean=log_alpha_mean,
            log_alpha_stddev=log_alpha_stddev,
            log_penalty_temperature=log_penalty_temperature,
            data=data,
            cfg=cfg,
            device=device,
            distributional=distributional,
            rd_var_support=rd_var_support,
            action_low=action_low,
            action_high=action_high,
        )

        sgd_steps += 1
        if sgd_steps % args.target_network_update_period == 0:
            target_actor.load_state_dict(actor.state_dict())
            target_qf.load_state_dict(qf.state_dict())

        if sgd_steps % args.log_frequency == 0:
            sps = int(global_step / (time.time() - start_time + 1e-9))
            wandb_module.log(
                {
                    "losses/qf_loss": q_loss_val,
                    "losses/qf_values": q_val,
                    "charts/SPS": sps,
                    **policy_metrics,
                },
                step=global_step,
            )

    ckpt_path = os.path.join(args.runs_dir, run_name, "agent.pt")
    if args.save_model or args.eval_episodes > 0:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(
            {
                "algo": algo_name,
                "args": vars(args),
                "actor": actor.state_dict(),
                "qf": qf.state_dict(),
                "policy_init_scale": cfg.policy_init_scale,
                "policy_min_scale": cfg.policy_min_scale,
            },
            ckpt_path,
        )
        wandb_module.save(ckpt_path)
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
    wandb_module.finish()
