"""
viz.py
------
Visualisation utilities for the ENSO latent attractor model.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


ATTRACTOR_COLORS = ["#2166ac", "#d6604d"]   # blue = 0, red = 1
K_COLORS = {-1.0: "#053061", -0.5: "#4393c3", 0.5: "#d6604d", 1.0: "#67001f"}
K_LABELS = {-1.0: "k=−1 (strong La Niña)", -0.5: "k=−½ (mod. La Niña)",
            0.5: "k=+½ (mod. El Niño)", 1.0: "k=+1 (strong El Niño)"}


def plot_series_and_regimes(
    y: np.ndarray,
    dates,
    i_seq: np.ndarray,
    k_seq: np.ndarray,
    title: str = "Nino3.4 — Latent Regime Assignment",
    ax=None,
) -> plt.Axes:
    """
    Plot the observed series with attractor-coloured background shading
    and k-level markers.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 4))

    T = len(y)
    x_vals = np.arange(T)

    # Background shading by attractor
    for t in range(T - 1):
        ax.axvspan(t, t + 1, alpha=0.15,
                   color=ATTRACTOR_COLORS[i_seq[t]], linewidth=0)

    # Observed series
    ax.plot(x_vals, y, color="black", lw=1.2, label="Nino3.4 (normalised)", zorder=3)
    ax.axhline(0, color="grey", lw=0.7, ls="--")

    # k-level markers
    for ki_val, color in K_COLORS.items():
        mask = np.isclose(k_seq, ki_val)
        ax.scatter(x_vals[mask], y[mask], color=color, s=18, zorder=4,
                   label=K_LABELS[ki_val])

    # Axis labels: every 4 years
    tick_idx = np.arange(0, T, 16)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(
        [str(dates[i].year) if i < len(dates) else "" for i in tick_idx],
        fontsize=8
    )
    ax.set_ylabel("Standardised anomaly")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7, ncol=3)

    patches = [mpatches.Patch(color=ATTRACTOR_COLORS[i], alpha=0.4,
                               label=f"Attractor {i}")
               for i in range(2)]
    ax.legend(handles=patches, loc="upper left", fontsize=8)
    return ax


def plot_reconstruction(
    y: np.ndarray,
    y_hat_seq: np.ndarray,
    dates,
    title: str = "Reconstruction",
    ax=None,
) -> plt.Axes:
    """Plot observed vs. fitted series."""
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 3))
    T = len(y)
    ax.plot(y, color="black", lw=1.2, label="Observed", zorder=3)
    ax.plot(y_hat_seq, color="tab:orange", lw=1.5, ls="--",
            label="Fitted", zorder=2)
    mse = np.mean((y - y_hat_seq) ** 2)
    ax.set_title(f"{title}  (RMSE={np.sqrt(mse):.3f})")
    ax.set_ylabel("Normalised anomaly")
    tick_idx = np.arange(0, T, 16)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([str(dates[i].year) for i in tick_idx], fontsize=8)
    ax.legend(fontsize=8)
    return ax


def plot_attractor_sequence(
    i_seq: np.ndarray,
    dates,
    title: str = "Attractor sequence",
    ax=None,
) -> plt.Axes:
    """Discrete plot of attractor index over time."""
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 2))
    T = len(i_seq)
    ax.step(np.arange(T), i_seq, where="post", color="black", lw=1.2)
    ax.fill_between(np.arange(T), 0, i_seq, step="post",
                    color=ATTRACTOR_COLORS[1], alpha=0.4)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Attr. 0\n(slow)", "Attr. 1\n(fast)"], fontsize=8)
    ax.set_ylim(-0.2, 1.2)
    tick_idx = np.arange(0, T, 16)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([str(dates[i].year) for i in tick_idx], fontsize=8)
    ax.set_title(title)
    return ax


def plot_energy_balance(
    delta_E_windows: np.ndarray,
    W_size: int = 4,
    title: str = "Energy balance per window  (target = 0)",
    ax=None,
) -> plt.Axes:
    """Bar chart of ΔE_dyn per window."""
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 3))
    n_w = len(delta_E_windows)
    colors = ["#d6604d" if v > 0 else "#2166ac" for v in delta_E_windows]
    ax.bar(np.arange(n_w), delta_E_windows, color=colors, alpha=0.8)
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xlabel(f"Window index  (each = {W_size} quarterly steps)")
    ax.set_ylabel("ΔE_dyn")
    ax.set_title(title)
    return ax


def plot_sa_convergence(E_history: list, ax=None) -> plt.Axes:
    """Energy vs. sweep number during simulated annealing."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    ax.plot(E_history, color="black", lw=1.2)
    ax.set_xlabel("Sweep")
    ax.set_ylabel("QUBO energy  x^T Q x")
    ax.set_title("Simulated annealing convergence")
    return ax


def plot_freq_grid(mse_grids: list, freq_grid: np.ndarray,
                   dT_list: list) -> plt.Figure:
    """MSE vs. frequency for each attractor (grid search result)."""
    M = len(mse_grids)
    fig, axes = plt.subplots(1, M, figsize=(12, 3), sharey=False)
    for i, ax in enumerate(axes):
        periods = 1.0 / (freq_grid * 4.0)   # quarterly -> years
        ax.plot(periods, mse_grids[i], color="black", lw=1.2)
        best_period = 1.0 / (dT_list[i] * 4.0)
        ax.axvline(best_period, color="tab:red", ls="--",
                   label=f"best={best_period:.1f} yr")
        ax.set_xlabel("Pseudo-period (years)")
        ax.set_ylabel("MSE")
        ax.set_title(f"Attractor {i} — frequency grid search")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def summary_figure(
    y, dates, i_seq_vit, k_seq_vit, i_seq_qubo, k_seq_qubo,
    y_hat_vit, y_hat_qubo, delta_E_vit, delta_E_qubo, E_history,
) -> plt.Figure:
    """4-panel summary: Viterbi vs QUBO results."""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)

    # Row 0: Viterbi regimes
    ax00 = fig.add_subplot(gs[0, 0])
    plot_series_and_regimes(y, dates, i_seq_vit, k_seq_vit,
                            title="Viterbi — regime assignment", ax=ax00)

    # Row 0: QUBO regimes
    ax01 = fig.add_subplot(gs[0, 1])
    plot_series_and_regimes(y, dates, i_seq_qubo, k_seq_qubo,
                            title="QUBO — regime assignment", ax=ax01)

    # Row 1: Reconstruction
    ax10 = fig.add_subplot(gs[1, 0])
    plot_reconstruction(y, y_hat_vit, dates, title="Viterbi reconstruction", ax=ax10)

    ax11 = fig.add_subplot(gs[1, 1])
    plot_reconstruction(y, y_hat_qubo, dates, title="QUBO reconstruction", ax=ax11)

    # Row 2: Energy balance
    ax20 = fig.add_subplot(gs[2, 0])
    plot_energy_balance(delta_E_vit, title="Viterbi — energy balance", ax=ax20)

    ax21 = fig.add_subplot(gs[2, 1])
    plot_energy_balance(delta_E_qubo, title="QUBO — energy balance (constrained)", ax=ax21)

    # Row 3: SA convergence (full width)
    ax30 = fig.add_subplot(gs[3, :])
    plot_sa_convergence(E_history, ax=ax30)

    return fig
