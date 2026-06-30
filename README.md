# Stabilizing Autoregressive Rollouts in Physics Emulators via Reinforcement Learning

## Install

```bash
uv sync
bash scripts/install_fluidframe.sh   # FluidFrame env only
uv run wandb login                   # optional
```

## Train a control policy

```bash
uv run python -m rl.ddpg --env-id dm_control/acrobot-swingup-v0 --total-timesteps 1_500_000
uv run python -m rl.sac  --env-id FluidFrameTaylorGreenContinuous-v0
```

Algorithms: `ppo`, `sac`, `ddpg`, `td3`, `mpo`, `dmpo`. Envs: `dm_control/<domain>-<task>-v0`, `FluidFrameTaylorGreenContinuous-v0`.

Checkpoints go to `runs/<run_name>/` (`agent.pt`, `best.pt`). Eval:

```bash
uv run python eval.py --checkpoint runs/<run_name>
```

## Next-state prediction

```bash
# 1. collect trajectories from a policy checkpoint
uv run python -m data.collect --checkpoint runs/<run_name>/agent.pt --num-episodes 500

# 2. supervised predictor
uv run python -m state_prediction.train --dataset-dir data/datasets/<dataset_name>

# 3. RL-trained predictor 
uv run python -m state_prediction.rl_train sac \
    --dataset-dir data/datasets/<dataset_name> \
    --frame-stack 4 --horizon 200 --total-timesteps 1_000_000
```

## Paper experiments

```bash
uv run python -m configs.run pointmass supervised
uv run python -m configs.run fluidframe rl_predictor
uv run python -m configs.run fluidframe all --figures
```

Stages: `control`, `collect`, `supervised`, `rl_predictor`, or `all`.
