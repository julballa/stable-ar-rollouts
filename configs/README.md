# Experiment configs

Paper runs for PointMass and FluidFrame. Shared hyperparams: `shared.yaml`.
Update `run_name` / `checkpoint` paths in each task YAML after training, or edit
the `commands` section to match your `runs/` and `data/datasets/` layout.

```bash
uv run python -m configs.run pointmass supervised
uv run python -m configs.run fluidframe rl_predictor
uv run python -m configs.run pointmass all
uv run python -m configs.run fluidframe all --figures
```

Stages: `control`, `collect`, `supervised`, `rl_predictor`, `all` (+ `ar_spread`, `qualitative` with `--figures`).
