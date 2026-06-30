"""Datasets for next-state prediction from collected trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _load_split(dataset_dir: Path, split: str) -> list[int]:
    splits = json.loads((dataset_dir / "splits.json").read_text())
    if split not in splits:
        raise KeyError(f"unknown split {split!r}; available: {list(splits)}")
    return list(splits[split])


def _episode_path(dataset_dir: Path, episode_id: int) -> Path:
    return dataset_dir / f"episode_{episode_id:05d}.npz"


def obs_norm_stats(dataset_dir: str | Path, split: str = "train",
                   eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Per-dim min-max stats ``(offset, scale)`` mapping obs to [-1, 1]."""
    root = Path(dataset_dir)
    chunks = [
        np.load(_episode_path(root, ep))["obs"].astype(np.float64)
        for ep in _load_split(root, split)
    ]
    allobs = np.concatenate(chunks, axis=0)                 # (N_total, obs_dim)
    lo = allobs.min(axis=0)
    hi = allobs.max(axis=0)
    offset = (hi + lo) / 2.0
    scale = (hi - lo) / 2.0
    scale = np.where(scale < eps, 1.0, scale)
    return offset.astype(np.float32), scale.astype(np.float32)


class TrajectoryPairDataset(Dataset):
    """``(stacked_input, next_obs)`` pairs; optional ``a_t`` when ``include_action``."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str = "train",
        include_action: bool = False,
        frame_stack: int = 1,
        obs_stats: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        root = Path(dataset_dir)
        episode_ids = _load_split(root, split)
        fs = int(frame_stack)
        if fs < 1:
            raise ValueError("frame_stack must be >= 1")
        # Optional per-dim obs normalization (offset/scale from obs_norm_stats,
        # mapping each dim to [-1, 1]). Applied to obs only (never the actions)
        # before windowing, so both the stacked inputs and the next-obs targets
        # live in normalized space.
        self.obs_stats = obs_stats

        inputs_chunks: list[np.ndarray] = []
        targets_chunks: list[np.ndarray] = []
        actions_chunks: list[np.ndarray] = []
        for ep in episode_ids:
            data = np.load(_episode_path(root, ep))
            obs = data["obs"]                # (T+1, obs_dim)
            acts = data["actions"]           # (T, act_dim)
            if obs_stats is not None:
                obs = (obs.astype(np.float32) - obs_stats[0]) / obs_stats[1]
            T_plus_1, base_d = obs.shape
            if T_plus_1 <= fs:
                continue  # episode shorter than the window; skip
            # Sliding windows of length fs ending at indices fs-1 .. T-1.
            # Result shape: (T - fs + 1, fs, base_d) → flatten last two dims.
            win = np.lib.stride_tricks.sliding_window_view(obs, fs, axis=0)  # (T_plus_1 - fs + 1, base_d, fs)
            win = np.ascontiguousarray(win.transpose(0, 2, 1))               # (..., fs, base_d)
            win_flat = win.reshape(win.shape[0], fs * base_d)                # (..., fs*base_d)
            # Pair each window (ending at t) with the next obs (at t+1). Drop
            # the last window since it ends at the final obs and has no target.
            inputs_chunks.append(win_flat[:-1])
            targets_chunks.append(obs[fs:])                                  # (T_plus_1 - fs, base_d)
            # action at the last frame of each window = acts[fs-1 + i] for i in [0, T_plus_1 - fs)
            actions_chunks.append(acts[fs - 1 : fs - 1 + (T_plus_1 - fs)])

        self.inputs = np.concatenate(inputs_chunks, axis=0).astype(np.float32)   # (N, fs*base_d)
        self.targets = np.concatenate(targets_chunks, axis=0).astype(np.float32) # (N, base_d)
        self.actions = np.concatenate(actions_chunks, axis=0).astype(np.float32) # (N, act_dim)
        self.include_action = include_action
        self.frame_stack = fs
        self.dataset_dir = str(root)
        self.split = split

    @property
    def obs_dim(self) -> int:
        return int(self.targets.shape[-1])

    @property
    def input_dim(self) -> int:
        return int(self.inputs.shape[-1])

    @property
    def act_dim(self) -> int:
        return int(self.actions.shape[-1])

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.inputs[idx])
        y = torch.from_numpy(self.targets[idx])
        if self.include_action:
            return x, torch.from_numpy(self.actions[idx]), y
        return x, y


class EpisodeDataset(Dataset):
    """One episode per item; lazy load via ``__getitem__``."""

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str = "val",
        max_episodes: int | None = None,
        obs_stats: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        root = Path(dataset_dir)
        ids = _load_split(root, split)
        if max_episodes is not None:
            ids = ids[:max_episodes]
        self.episode_ids = ids
        self.root = root
        # Same optional per-dim obs standardization as TrajectoryPairDataset, so
        # the AR-rollout eval runs in the same space the model was trained on.
        self.obs_stats = obs_stats

    def __len__(self) -> int:
        return len(self.episode_ids)

    def __getitem__(self, idx: int) -> dict:
        ep = self.episode_ids[idx]
        data = np.load(_episode_path(self.root, ep))
        obs = data["obs"].astype(np.float32)
        if self.obs_stats is not None:
            obs = (obs - self.obs_stats[0]) / self.obs_stats[1]
        return {
            "obs": torch.from_numpy(obs),
            "actions": torch.from_numpy(data["actions"].astype(np.float32)),
            "rewards": torch.from_numpy(data["rewards"].astype(np.float32)),
            "episode_id": int(data["episode_id"]),
        }


def collate_episodes(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad episodes to max length; returns ``(obs, actions, lengths)``."""
    obs_dim = batch[0]["obs"].shape[1]
    act_dim = batch[0]["actions"].shape[1]
    Tplus1_max = max(b["obs"].shape[0] for b in batch)
    T_max = Tplus1_max - 1
    obs_out = torch.full((len(batch), Tplus1_max, obs_dim), float("nan"), dtype=torch.float32)
    act_out = torch.full((len(batch), T_max, act_dim), float("nan"), dtype=torch.float32)
    lengths = torch.zeros(len(batch), dtype=torch.long)
    for i, b in enumerate(batch):
        T_plus_1 = b["obs"].shape[0]
        T = b["actions"].shape[0]
        obs_out[i, :T_plus_1] = b["obs"]
        act_out[i, :T] = b["actions"]
        lengths[i] = T
    return obs_out, act_out, lengths
