"""CLI: train ``rl/*.py`` on StatePrediction-v0 with typed flags → env vars."""

from __future__ import annotations

import argparse
import importlib
import os
import sys


ALGO_CHOICES = ("ppo", "sac", "ddpg", "td3", "mpo", "dmpo")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="state_prediction.rl_train",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    parser.add_argument("algo", choices=ALGO_CHOICES, help="Which rl/<algo>.py to invoke.")
    parser.add_argument(
        "--dataset-dir", required=True,
        help="Path to a data.collect dataset (contains splits.json + episode_*.npz).",
    )
    parser.add_argument("--frame-stack", type=int, default=1)
    parser.add_argument("--episode-length", type=int, default=1000,
                        help="Max training episode steps (eval length is --horizon).")
    parser.add_argument("--split", default="train",
                        choices=("train", "val", "test"),
                        help="Dataset split for training rollouts.")
    parser.add_argument("--start-cutoff", type=int, default=0,
                        help="Skip first N timesteps when sampling episode starts.")
    parser.add_argument("--teacher-force-eval", action=argparse.BooleanOptionalAction, default=True,
                        help="Also log teacher-forced eval panels.")
    parser.add_argument("--horizon", type=int, default=200,
                        help="Eval AR rollout horizon (match supervised --horizon).")
    parser.add_argument("--clip-actions", action=argparse.BooleanOptionalAction, default=True,
                        help="Clip predictions to train-split obs range.")
    parser.add_argument("--delta-action", action=argparse.BooleanOptionalAction, default=True,
                        help="Predict obs delta (s_{t+1}=s_t+a) instead of absolute next obs.")
    parser.add_argument("--action-conditioning", action=argparse.BooleanOptionalAction, default=False,
                        help="Concat source action a_t to the observation.")
    parser.add_argument("--normalize-obs", action=argparse.BooleanOptionalAction, default=False)
    args, remaining = parser.parse_known_args()

    os.environ["STATE_PREDICTION_DATASET_DIR"] = os.path.abspath(os.path.expanduser(args.dataset_dir))
    os.environ["STATE_PREDICTION_FRAME_STACK"] = str(args.frame_stack)
    os.environ["STATE_PREDICTION_EPISODE_LENGTH"] = str(args.episode_length)
    os.environ["STATE_PREDICTION_HORIZON"] = str(args.horizon)
    os.environ["STATE_PREDICTION_SPLIT"] = str(args.split)
    os.environ["STATE_PREDICTION_START_CUTOFF"] = str(args.start_cutoff)
    os.environ["STATE_PREDICTION_TEACHER_FORCE_EVAL"] = "1" if args.teacher_force_eval else "0"
    os.environ["STATE_PREDICTION_CLIP_ACTIONS"] = "1" if args.clip_actions else "0"
    os.environ["STATE_PREDICTION_ACTION_CONDITIONING"] = "1" if args.action_conditioning else "0"
    os.environ["STATE_PREDICTION_DELTA_ACTION"] = "1" if args.delta_action else "0"
    os.environ["STATE_PREDICTION_NORMALIZE_OBS"] = "1" if args.normalize_obs else "0"
    os.environ["STATE_PREDICTION_TRAINING_MODE"] = "rl"

    if args.algo == "td3":
        def _passed(*flags):
            return any(a == f or a.startswith(f + "=") for a in remaining for f in flags)
        if not _passed("--actor-activation"):
            remaining = ["--actor-activation", "silu", *remaining]
        if not _passed("--actor-squash", "--no-actor-squash"):
            remaining = ["--no-actor-squash", *remaining]

    if not any(arg == "--wandb-project" or arg.startswith("--wandb-project=") for arg in remaining):
        remaining = ["--wandb-project", "stable-ar-rollouts-prediction", *remaining]

    sys.argv = [sys.argv[0], "--env-id", "StatePrediction-v0", *remaining]
    importlib.import_module(f"rl.{args.algo}").main()


if __name__ == "__main__":
    main()
