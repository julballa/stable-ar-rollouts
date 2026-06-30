"""Run paper experiment stages from configs/*.yaml."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent

TASKS = {
    "pointmass": CONFIG_DIR / "pointmass.yaml",
    "fluidframe": CONFIG_DIR / "fluidframe.yaml",
}

PIPELINE = ("control", "collect", "supervised", "rl_predictor")
FIGURES = ("ar_spread", "qualitative")


def _load(name: str) -> dict:
    path = TASKS.get(name)
    if not path:
        raise SystemExit(f"unknown task {name!r}; use: {', '.join(sorted(TASKS))}")
    return yaml.safe_load(path.read_text())


def _argv(task: dict, stage: str) -> list[str]:
    spec = (task.get("commands") or {}).get(stage)
    if not spec:
        raise SystemExit(f"no stage {stage!r} in {task['task']}")
    if isinstance(spec, dict):
        return [str(spec["module"]), *[str(x) for x in spec.get("args", [])]]
    return [str(x) for x in spec]


def _run(argv: list[str]) -> None:
    subprocess.run([sys.executable, "-m", *argv], cwd=ROOT, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=sorted(TASKS))
    p.add_argument("stage", nargs="?", default="all",
                     help="control | collect | supervised | rl_predictor | all")
    p.add_argument("--figures", action="store_true",
                   help="with all, also run ar_spread + qualitative")
    args = p.parse_args()

    task = _load(args.task)
    commands = task.get("commands") or {}

    if args.stage == "all":
        stages = [*PIPELINE, *(s for s in FIGURES if args.figures)]
        for stage in stages:
            if stage in commands:
                _run(_argv(task, stage))
        return

    if args.stage not in commands:
        raise SystemExit(f"unknown stage {args.stage!r}; use: {', '.join(commands)} or all")
    _run(_argv(task, args.stage))


if __name__ == "__main__":
    main()
