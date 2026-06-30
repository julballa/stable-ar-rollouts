"""Shared true-vs-predicted AR rollout plotting for supervised and RL."""

from __future__ import annotations

import numpy as np


_ACROBOT_OBS_LABELS: list[str] = [
    r"$\cos\theta_1$", r"$\sin\theta_1$",
    r"$\cos\theta_2$", r"$\sin\theta_2$",
    r"$\dot\theta_1$", r"$\dot\theta_2$",
]

# dm_control/point_mass: [x, y, ẋ, ẏ]
_POINTMASS_OBS_LABELS: list[str] = [
    r"$x$", r"$y$", r"$\dot x$", r"$\dot y$",
]

_ENV_OBS_LABELS: dict[str, list[str]] = {
    "Pendulum-v1": [r"$\cos\theta$", r"$\sin\theta$", r"$\dot\theta$"],
    "Acrobot-v1": _ACROBOT_OBS_LABELS,
    "MountainCarContinuous-v0": ["position", "velocity"],
}

# FluidFrame obs: [ω/u0, cos φ, sin φ, ∂xω, ∂yω]
_FLUIDFRAME_OBS_LABELS: list[str] = [
    r"$\omega/u_0$", r"$\cos\varphi$", r"$\sin\varphi$",
    r"$\partial_x\omega$", r"$\partial_y\omega$",
]


def obs_labels_for_env(env_id, obs_dim=None) -> list[str] | None:
    """Per-dim obs labels for known envs; None → generic ``obs[d]``."""
    if not env_id:
        return None
    eid = str(env_id)
    if "FluidFrame" in eid:
        labels: list[str] | None = _FLUIDFRAME_OBS_LABELS
    elif "acrobot" in eid.lower():  # gym Acrobot-v* and dm_control/acrobot-swingup-*
        labels = _ACROBOT_OBS_LABELS
    elif "point_mass" in eid.lower() or "pointmass" in eid.lower():
        labels = _POINTMASS_OBS_LABELS
    else:
        labels = _ENV_OBS_LABELS.get(eid)
        if labels is None:  # tolerate version-suffix drift, e.g. Pendulum-v2
            base = eid.split("-")[0]
            labels = next(
                (v for k, v in _ENV_OBS_LABELS.items() if k.split("-")[0] == base),
                None,
            )
    if labels is None:
        return None
    if obs_dim is not None and len(labels) != int(obs_dim):
        return None
    return labels


def plot_rollout_panel(truth, pred, *, title: str, xlabel: str = "Rollout Horizon",
                       labels: list[str] | None = None,
                       vline: float | None = None, vline_label: str | None = None):
    """True vs predicted rollout panels; caller closes the figure."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    truth = np.asarray(truth)
    pred = np.asarray(pred)
    H, D = truth.shape
    show_vline = vline is not None and np.isfinite(vline) and 0.0 <= float(vline) <= H
    fig, axes = plt.subplots(D, 1, figsize=(8, max(2.0, 1.6 * D)), sharex=True)
    if D == 1:
        axes = [axes]
    for d in range(D):
        axes[d].plot(truth[:, d], label="true", color="black", linewidth=1.4)
        axes[d].plot(pred[:, d], label="predicted", color="tab:orange",
                     linestyle="--", linewidth=1.4)
        if show_vline:
            axes[d].axvline(
                float(vline), color="tab:blue", linestyle=":", linewidth=1.3,
                label=(vline_label or "E[terminal horizon]") if d == 0 else None,
            )
        ylab = labels[d] if (labels is not None and d < len(labels)) else f"obs[{d}]"
        axes[d].set_ylabel(ylab, fontsize=9)
        axes[d].tick_params(labelsize=8)
        axes[d].grid(alpha=0.25)
        if d == 0:
            axes[d].legend(loc="upper right", fontsize=8, frameon=False)
    axes[-1].set_xlabel(xlabel, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_rollout_compare(truth, preds, *, col_titles, labels=None,
                         xlabel: str = "Rollout Horizon",
                         vline: float | None = None, vline_label: str | None = None,
                         colors=None, suptitle: str | None = None):
    """Side-by-side model rollouts over shared ground truth."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    truth = np.asarray(truth)
    preds = [np.asarray(p) for p in preds]
    H, D = truth.shape
    C = len(preds)
    show_vline = vline is not None and np.isfinite(vline) and 0.0 <= float(vline) <= H
    colors = colors or ["tab:orange", "tab:blue", "tab:green", "tab:red"]
    fig, axes = plt.subplots(D, C, figsize=(4.2 * C, max(2.0, 1.5 * D)),
                             sharex=True, squeeze=False)
    for c in range(C):
        for d in range(D):
            ax = axes[d][c]
            ax.plot(truth[:, d], color="black", linewidth=1.4,
                    label="true" if d == 0 else None)
            ax.plot(preds[c][:, d], color=colors[c % len(colors)], linestyle="--",
                    linewidth=1.4, label="predicted" if d == 0 else None)
            if show_vline:
                ax.axvline(float(vline), color="gray", linestyle=":", linewidth=1.0,
                           label=(vline_label or "E[terminal horizon]")
                           if (d == 0 and c == 0) else None)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.25)
            if c == 0:
                ylab = labels[d] if (labels is not None and d < len(labels)) else f"obs[{d}]"
                ax.set_ylabel(ylab, fontsize=9)
            if d == 0:
                ax.set_title(col_titles[c], fontsize=10)
                ax.legend(loc="upper right", fontsize=8, frameon=False)
            if d == D - 1:
                ax.set_xlabel(xlabel, fontsize=9)
    for d in range(D):
        lims = [axes[d][c].get_ylim() for c in range(C)]
        lo = min(l for l, _ in lims)
        hi = max(h for _, h in lims)
        for c in range(C):
            axes[d][c].set_ylim(lo, hi)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


# Colorblind-safe qualitative palette (Wong 2011) for prediction series.
_OVERLAY_COLORS = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]


def plot_rollout_overlay(truth, preds, *, series_labels, labels=None,
                         xlabel: str = "Rollout Horizon", ylabel: str | None = None,
                         vline: float | None = None, vline_label: str | None = None,
                         colors=None, suptitle: str | None = None):
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    truth = np.asarray(truth)
    preds = [np.asarray(p) for p in preds]
    H, D = truth.shape
    show_vline = vline is not None and np.isfinite(vline) and 0.0 <= float(vline) <= H
    colors = colors or _OVERLAY_COLORS
    x = np.arange(H)

    fig, axes = plt.subplots(
        D, 1, figsize=(7.5, 1.4 * D + 0.4), sharex=True, layout="constrained",
    )
    if D == 1:
        axes = [axes]

    for d in range(D):
        ax = axes[d]
        for s, pred in enumerate(preds):
            ax.plot(x, pred[:, d], color=colors[s % len(colors)], linestyle="-",
                    linewidth=1.6, alpha=0.95, solid_capstyle="round",
                    label=series_labels[s] if d == 0 else None)
        ax.plot(x, truth[:, d], color="0.1", linewidth=2.0, zorder=5,
                label="Ground Truth" if d == 0 else None)
        if show_vline:
            ax.axvline(float(vline), color="0.5", linestyle=":", linewidth=1.1,
                       zorder=1, label=(vline_label or "E[terminal horizon]") if d == 0 else None)

        ylab = labels[d] if (labels is not None and d < len(labels)) else f"obs[{d}]"
        ax.set_ylabel(ylab, rotation=0, ha="right", va="center", labelpad=10, fontsize=13)
        ax.tick_params(labelsize=9, length=3, width=0.8)
        ax.grid(True, alpha=0.28, linewidth=0.6)
        ax.margins(x=0)
        ax.set_xlim(left=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.8)

    axes[-1].set_xlabel(xlabel, fontsize=11)

    handles, lbls = axes[0].get_legend_handles_labels()
    order = sorted(range(len(lbls)), key=lambda i: 0 if lbls[i] == "Ground Truth" else 1)
    handles, lbls = [handles[i] for i in order], [lbls[i] for i in order]
    fig.legend(handles, lbls, loc="outside upper center", ncol=len(lbls),
               frameon=False, fontsize=10.5, handlelength=2.2, columnspacing=1.8,
               title=suptitle or None,
               title_fontproperties={"size": 14, "weight": "medium"})
    if ylabel:
        fig.supylabel(ylabel, fontsize=13)
    return fig


def _draw_overlay_axes(axes, truth, preds, *, series_labels, labels=None,
                       colors=None, xlabel: str = "Rollout Horizon"):
    """Draw overlay panels onto existing axes."""
    truth = np.asarray(truth)
    preds = [np.asarray(p) for p in preds]
    H, D = truth.shape
    colors = colors or _OVERLAY_COLORS
    x = np.arange(H)
    for d in range(D):
        ax = axes[d]
        ax.plot(x, truth[:, d], color="0.1", linewidth=2.0, zorder=2,
                label="Ground Truth" if d == 0 else None)
        for s, pred in enumerate(preds):
            ax.plot(x, pred[:, d], color=colors[s % len(colors)], linestyle="-",
                    linewidth=1.6, alpha=0.95, solid_capstyle="round",
                    zorder=3 + s, label=series_labels[s] if d == 0 else None)
        ylab = labels[d] if (labels is not None and d < len(labels)) else f"obs[{d}]"
        ax.set_ylabel(ylab, rotation=0, ha="right", va="center", labelpad=3, fontsize=13)
        ax.tick_params(labelsize=9, length=3, width=0.8)
        ax.grid(True, alpha=0.28, linewidth=0.6)
        ax.margins(x=0)
        ax.set_xlim(left=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.8)
    axes[-1].set_xlabel(xlabel, fontsize=11)
    return axes


def _draw_error_axes(axes, truth, preds, *, series_labels, colors=None,
                     xlabel: str = "Rollout Horizon", logy: bool = False):
    """Draw per-dim |pred-truth| onto existing axes."""
    truth = np.asarray(truth)
    preds = [np.asarray(p) for p in preds]
    H, D = truth.shape
    colors = colors or _OVERLAY_COLORS
    x = np.arange(H)
    for d in range(D):
        ax = axes[d]
        for s, pred in enumerate(preds):
            err = np.abs(pred[:, d] - truth[:, d])
            ax.plot(x, err, color=colors[s % len(colors)], linewidth=1.4,
                    alpha=0.95, solid_capstyle="round",
                    label=series_labels[s] if d == 0 else None)
        if logy:
            ax.set_yscale("log")
        ax.tick_params(labelsize=9, length=3, width=0.8)
        ax.grid(True, alpha=0.28, linewidth=0.6)
        ax.margins(x=0)
        ax.set_xlim(left=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.8)
    axes[-1].set_xlabel(xlabel, fontsize=11)
    return axes


def plot_error_overlay(truth, preds, *, series_labels, labels=None,
                       xlabel: str = "Rollout Horizon", ylabel: str | None = None,
                       colors=None, suptitle: str | None = None, logy: bool = False):
    """Per-dim absolute error panels (one curve per model)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    truth = np.asarray(truth)
    preds = [np.asarray(p) for p in preds]
    H, D = truth.shape
    colors = colors or _OVERLAY_COLORS
    x = np.arange(H)

    fig, axes = plt.subplots(
        D, 1, figsize=(7.5, 1.4 * D + 0.4), sharex=True, layout="constrained",
    )
    if D == 1:
        axes = [axes]

    for d in range(D):
        ax = axes[d]
        for s, pred in enumerate(preds):
            err = np.abs(pred[:, d] - truth[:, d])
            ax.plot(x, err, color=colors[s % len(colors)], linewidth=1.6,
                    alpha=0.95, solid_capstyle="round",
                    label=series_labels[s] if d == 0 else None)
        if logy:
            ax.set_yscale("log")
        ylab = labels[d] if (labels is not None and d < len(labels)) else f"obs[{d}]"
        ax.set_ylabel(ylab, rotation=0, ha="right", va="center", labelpad=10, fontsize=13)
        ax.tick_params(labelsize=9, length=3, width=0.8)
        ax.grid(True, alpha=0.28, linewidth=0.6)
        ax.margins(x=0)
        ax.set_xlim(left=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.8)

    axes[-1].set_xlabel(xlabel, fontsize=11)

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="outside upper center", ncol=len(lbls),
               frameon=False, fontsize=10.5, handlelength=2.2, columnspacing=1.8,
               title=suptitle or None,
               title_fontproperties={"size": 14, "weight": "medium"})
    if ylabel:
        fig.supylabel(ylabel, fontsize=13)
    return fig


def plot_teaser_trajectory(truth, preds, *, series_labels, heading_dims=(1, 2),
                           pos_dims=None, figsize=(5.0, 4.2), title: str | None = None,
                           colors=None, legend: bool = True, start_marker: bool = True):
    """2D trajectory teaser from obs (position dims or integrated heading)."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    colors = colors or _OVERLAY_COLORS
    styles = [(0, (5, 2)), "-", (0, (1, 1)), (0, (3, 1, 1, 1))]

    def _path(a):
        a = np.asarray(a)
        if pos_dims is not None:
            return np.stack([a[:, pos_dims[0]], a[:, pos_dims[1]]], axis=1)
        h = np.stack([a[:, heading_dims[0]], a[:, heading_dims[1]]], axis=1)
        n = np.linalg.norm(h, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return np.cumsum(h / n, axis=0)  # unit-speed integration from the origin

    pt = _path(truth)
    pp = [_path(p) for p in preds]

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    for s, p in enumerate(pp):
        ax.plot(p[:, 0], p[:, 1], color=colors[s % len(colors)],
                linestyle=styles[s % len(styles)], linewidth=2.0, alpha=0.95,
                solid_capstyle="round", label=series_labels[s])
    ax.plot(pt[:, 0], pt[:, 1], color="0.1", linewidth=1.9, zorder=5,
            solid_capstyle="round", label="Ground Truth")
    if start_marker:
        ax.scatter([pt[0, 0]], [pt[0, 1]], color="#1a9850", s=55, zorder=6,
                   edgecolor="white", linewidth=0.8)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("$x$", fontsize=13)
    ax.set_ylabel("$y$", fontsize=13)
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.22, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=13, fontweight="medium")
    if legend:
        ax.legend(loc="best", frameon=False, fontsize=10.5)
    return fig


def sanitize_key(label: str) -> str:
    """Mathtext obs label → wandb-safe metric key."""
    import re

    s = str(label).replace("$", "").replace("\\", "")
    s = re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")
    return s or "dim"


def jitter_metric(truth, pred):
    """Mean |Δ error| over rollout (jitter proxy). Returns (overall, per_dim)."""
    truth = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = pred - truth  # (H, D)
    D = err.shape[1] if err.ndim == 2 else 1
    if err.shape[0] < 2:
        return 0.0, np.zeros(D)
    de = np.abs(np.diff(err, axis=0))  # (H-1, D)
    per_dim = de.mean(axis=0)          # (D,)
    return float(per_dim.mean()), per_dim


def plot_error_panel(truth, pred, *, title: str, xlabel: str = "Rollout Horizon",
                     labels: list[str] | None = None):
    """Per-dim |pred-truth| on one axes."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    truth = np.asarray(truth)
    pred = np.asarray(pred)
    err = np.abs(pred - truth)
    H, D = err.shape
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for d in range(D):
        lab = labels[d] if (labels is not None and d < len(labels)) else f"obs[{d}]"
        ax.plot(err[:, d], linewidth=1.1, alpha=0.85, label=lab)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("|error|", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=min(D, 3))
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_rollout_panels(
    truths,
    preds,
    *,
    title_prefix: str = "Val episode",
    xlabel: str = "Rollout Horizon",
    labels: list[str] | None = None,
    vline: float | None = None,
    vline_label: str | None = None,
) -> list:
    """One rollout panel figure per batch episode."""
    truths = np.asarray(truths)
    preds = np.asarray(preds)
    B = truths.shape[0]
    return [
        plot_rollout_panel(
            truths[b], preds[b],
            title=f"{title_prefix} {b} — true vs predicted (Rollout)",
            xlabel=xlabel,
            labels=labels,
            vline=vline,
            vline_label=vline_label,
        )
        for b in range(B)
    ]
