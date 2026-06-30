"""PPO (CleanRL-style): discrete and Box action spaces."""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
import wandb
from gymnasium.wrappers.normalize import RunningMeanStd
from torch.distributions import Categorical, Normal

import envs as _envs  # registers FluidFrameTaylorGreen-v0


@dataclass
class Args:
    exp_name: str = "ppo"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    wandb_project: str = "stable-ar-rollouts"
    wandb_entity: str | None = None
    wandb_mode: str = "online"  # "online" | "offline" | "disabled"
    wandb_run_id: str | None = None  # set for resuming a run
    capture_video: bool = False
    save_model: bool = True  # write <runs_dir>/<run_name>/agent.pt (disable: --no-save-model)
    save_best: bool = True  # also write best.pt whenever rolling-mean return improves
    best_window: int = 100  # rolling-window length (episodes) for the best-return mean
    save_every: int = 0  # if > 0, save runs/<run>/checkpoints/ckpt_step_*.pt every this many env steps
    runs_dir: str = "runs"  # where wandb / videos / checkpoints go
    eval_episodes: int = 10  # post-train eval episodes (0 = skip); reloads from saved agent.pt

    env_id: str = "dm_control/acrobot-swingup-v0"
    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    num_envs: int = 4
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    hidden_dim: int = 64  # MLP width for actor + critic

    # Policy-mean architecture (warm-start matches supervised MLPDynamics).
    actor_hidden_dim: int | None = None  # None -> hidden_dim
    actor_num_hidden_layers: int = 2
    actor_activation: str = "tanh"
    init_from_supervised: str = ""
    """Warm-start policy mean from supervised predictor.pt; disables obs norm."""
    warmstart_init_std: float = 0.1
    """Initial policy std as fraction of each action dim half-range."""
    kl_ref_coef: float = 0.0
    """KL penalty to frozen warm-start policy (RLHF-style); 0 disables."""

    # filled at runtime
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


_PPO_ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU,
                    "gelu": nn.GELU, "elu": nn.ELU}


class Agent(nn.Module):
    """Shared body; configurable policy-mean MLP for warm-start."""

    def __init__(self, envs, hidden_dim: int = 64, actor_hidden_dim: int | None = None,
                 actor_num_hidden_layers: int = 2, actor_activation: str = "tanh"):
        super().__init__()
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        act_space = envs.single_action_space
        self.is_continuous = isinstance(act_space, gym.spaces.Box)
        act_out = int(np.prod(act_space.shape)) if self.is_continuous else int(act_space.n)

        h = hidden_dim
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, h)), nn.Tanh(),
            layer_init(nn.Linear(h, h)), nn.Tanh(),
            layer_init(nn.Linear(h, 1), std=1.0),
        )
        ah = int(actor_hidden_dim or hidden_dim)
        act_cls = _PPO_ACTIVATIONS[actor_activation]
        actor_layers = [layer_init(nn.Linear(obs_dim, ah)), act_cls()]
        for _ in range(int(actor_num_hidden_layers) - 1):
            actor_layers += [layer_init(nn.Linear(ah, ah)), act_cls()]
        actor_layers += [layer_init(nn.Linear(ah, act_out), std=0.01)]
        self.actor = nn.Sequential(*actor_layers)
        if self.is_continuous:
            self.actor_logstd = nn.Parameter(torch.zeros(1, act_out))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        if self.is_continuous:
            mean = self.actor(x)
            logstd = self.actor_logstd.expand_as(mean)
            dist = Normal(mean, logstd.exp())
            if action is None:
                action = dist.sample()
            logprob = dist.log_prob(action).sum(1)
            entropy = dist.entropy().sum(1)
        else:
            dist = Categorical(logits=self.actor(x))
            if action is None:
                action = dist.sample()
            logprob = dist.log_prob(action)
            entropy = dist.entropy()
        return action, logprob, entropy, self.critic(x)


def main():
    args = tyro.cli(Args)
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    args.num_iterations = args.total_timesteps // args.batch_size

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

    probe = gym.make(args.env_id, **_envs.gym_make_kwargs(args.env_id))
    probe = gym.wrappers.FlattenObservation(probe)

    # Warm-start: disable obs/reward normalization so actor sees fixed-scale obs.
    ws = bool(args.init_from_supervised)
    shared_obs_rms = None
    if isinstance(probe.action_space, gym.spaces.Box) and not ws:
        shared_obs_rms = RunningMeanStd(shape=probe.observation_space.shape)
    probe.close()

    envs = gym.vector.SyncVectorEnv(
        [_envs.make_env(
            args.env_id,
            i,
            args.capture_video,
            run_name,
            args.gamma,
            normalize=not ws,
            runs_dir=args.runs_dir,
            shared_obs_rms=shared_obs_rms,
        )
         for i in range(args.num_envs)]
    )
    is_continuous = isinstance(envs.single_action_space, gym.spaces.Box)
    assert is_continuous or isinstance(envs.single_action_space, gym.spaces.Discrete), \
        "only Box or Discrete action spaces supported"

    if args.init_from_supervised:
        # Match actor architecture to supervised checkpoint.
        _sa = (torch.load(args.init_from_supervised, map_location="cpu",
                          weights_only=False).get("args", {}) or {})
        args.actor_hidden_dim = int(_sa.get("hidden_dim", 256))
        args.actor_num_hidden_layers = int(_sa.get("num_hidden_layers", 2))
        args.actor_activation = str(_sa.get("activation", "silu"))

    agent = Agent(
        envs, hidden_dim=args.hidden_dim,
        actor_hidden_dim=args.actor_hidden_dim,
        actor_num_hidden_layers=args.actor_num_hidden_layers,
        actor_activation=args.actor_activation,
    ).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    ref_actor = ref_logstd = None
    if args.init_from_supervised:
        import copy as _copy

        from state_prediction.warmstart import copy_supervised_into, log_warmstart_rollout

        copy_supervised_into(agent.actor, args.init_from_supervised, device)
        if is_continuous:
            low = torch.as_tensor(envs.single_action_space.low, dtype=torch.float32)
            high = torch.as_tensor(envs.single_action_space.high, dtype=torch.float32)
            std0 = (args.warmstart_init_std * ((high - low) / 2.0)).clamp(min=1e-6)
            agent.actor_logstd.data = std0.log().unsqueeze(0).to(device)

        if args.kl_ref_coef > 0.0 and is_continuous:
            ref_actor = _copy.deepcopy(agent.actor).eval()
            for p in ref_actor.parameters():
                p.requires_grad_(False)
            ref_logstd = agent.actor_logstd.detach().clone()

        @torch.no_grad()
        def _ws_policy(o):
            ot = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
            return agent.actor(ot).cpu().numpy().squeeze(0)

        log_warmstart_rollout(_ws_policy, device)  # init panel vs supervised (policy mean)

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape if is_continuous else ()
    act_dtype = torch.float32 if is_continuous else torch.long

    obs = torch.zeros((args.num_steps, args.num_envs) + obs_shape, device=device)
    actions = torch.zeros((args.num_steps, args.num_envs) + act_shape, dtype=act_dtype, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    from rl.checkpoint import BestCheckpointer, PeriodicCheckpointer, record_run_metadata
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

    def _build_ppo_ckpt() -> dict:
        ckpt = {"algo": "ppo", "args": vars(args), "agent": agent.state_dict()}
        # obs_rms updated in-place by wrappers; snapshot current values.
        rms = shared_obs_rms
        if rms is None:
            norm_wrapper = _envs.find_wrapper(envs.envs[0], gym.wrappers.NormalizeObservation)
            rms = norm_wrapper.obs_rms if norm_wrapper is not None else None
        if rms is not None:
            ckpt["obs_rms_mean"] = np.asarray(rms.mean)
            ckpt["obs_rms_var"] = np.asarray(rms.var)
        return ckpt

    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs_np, reward, terms, truncs, infos = envs.step(action.cpu().numpy())
            done_np = np.logical_or(terms, truncs)
            rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device).view(-1)

            # Bootstrap value at truncation boundaries
            if "final_observation" in infos:
                for i, fo in enumerate(infos["final_observation"]):
                    if fo is not None and truncs[i]:
                        with torch.no_grad():
                            fo_t = torch.as_tensor(fo, dtype=torch.float32, device=device).unsqueeze(0)
                            v_final = agent.get_value(fo_t).flatten().item()
                        rewards[step, i] += args.gamma * v_final

            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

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
                        if best_ckpt.update(r, _build_ppo_ckpt, global_step=global_step):
                            print(f"  new best return (window={args.best_window}): {best_ckpt.best:.2f} -> best.pt")
                            wandb.log({"charts/best_return_mean": best_ckpt.best}, step=global_step)
            if periodic_ckpt.maybe_save(global_step, _build_ppo_ckpt):
                print(f"  periodic ckpt @ step {global_step} -> {periodic_ckpt.saved_paths[-1]}")

        with torch.no_grad():
            next_value = agent.get_value(next_obs).flatten()
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        b_obs = obs.reshape((-1,) + obs_shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + act_shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        b_inds = np.arange(args.batch_size)
        clipfracs = []
        approx_kl = torch.tensor(0.0, device=device)
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb_inds = b_inds[start : start + args.minibatch_size]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                # KL to frozen warm-start policy (diagonal Gaussian).
                kl_ref = torch.tensor(0.0, device=device)
                if ref_actor is not None and args.kl_ref_coef > 0.0:
                    mean_p = agent.actor(b_obs[mb_inds])
                    logstd_p = agent.actor_logstd.expand_as(mean_p)
                    with torch.no_grad():
                        mean_q = ref_actor(b_obs[mb_inds])
                        logstd_q = ref_logstd.expand_as(mean_p)
                    var_p, var_q = (2 * logstd_p).exp(), (2 * logstd_q).exp()
                    kl_ref = (
                        logstd_q - logstd_p
                        + (var_p + (mean_p - mean_q) ** 2) / (2 * var_q)
                        - 0.5
                    ).sum(1).mean()
                    loss = loss + args.kl_ref_coef * kl_ref

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        sps = int(global_step / (time.time() - start_time))
        wandb.log(
            {
                "charts/learning_rate": optimizer.param_groups[0]["lr"],
                "charts/SPS": sps,
                "losses/value_loss": v_loss.item(),
                "losses/policy_loss": pg_loss.item(),
                "losses/entropy": entropy_loss.item(),
                "losses/approx_kl": approx_kl.item(),
                "losses/kl_ref": float(kl_ref.item()) if ref_actor is not None else 0.0,
                "losses/clipfrac": float(np.mean(clipfracs)),
                "losses/explained_variance": explained_var,
            },
            step=global_step,
        )
        print(f"iter={iteration}/{args.num_iterations} step={global_step} SPS={sps}")

    obs_rms = shared_obs_rms
    if obs_rms is None:
        norm_wrapper = _envs.find_wrapper(envs.envs[0], gym.wrappers.NormalizeObservation)
        obs_rms = norm_wrapper.obs_rms if norm_wrapper is not None else None

    ckpt_path = os.path.join(args.runs_dir, run_name, "agent.pt")
    if args.save_model or args.eval_episodes > 0:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        ckpt = {"algo": "ppo", "args": vars(args), "agent": agent.state_dict()}
        if obs_rms is not None:
            ckpt["obs_rms_mean"] = np.asarray(obs_rms.mean)
            ckpt["obs_rms_var"] = np.asarray(obs_rms.var)
        torch.save(ckpt, ckpt_path)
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
