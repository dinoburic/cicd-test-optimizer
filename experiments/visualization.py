"""Plotting helpers (matplotlib) for experimental results.

Every algorithm keeps the same colour and marker in every figure, so a reader
who learns "2-opt is orange" can rely on it across slides. Optimizers use the
categorical palette (validated for colour-vision deficiency); the two baselines
are grey and dashed because they are reference lines, not competitors. Markers
differ per algorithm, so identity never depends on colour alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

STYLES: dict[str, dict] = {
    "Originalni redoslijed": {"color": "#666666", "marker": "x", "linestyle": "--"},
    "Slučajni redoslijed": {"color": "#9c9c9c", "marker": "+", "linestyle": "--"},
    "Nearest Neighbour": {"color": "#257de0", "marker": "o", "linestyle": "-"},
    "2-opt": {"color": "#f47230", "marker": "s", "linestyle": "-"},
    "Or-opt": {"color": "#00b894", "marker": "^", "linestyle": "-"},
    "Simulirano kaljenje": {"color": "#f2a600", "marker": "D", "linestyle": "-"},
    "Held–Karp": {"color": "#6a4ce2", "marker": "v", "linestyle": "-"},
}
"""Fixed style per algorithm label (the legend order is this order)."""


def plot_metric(
    results: pd.DataFrame,
    value: str,
    path: Path,
    title: str,
    ylabel: str,
    x: str = "n",
    xlabel: str = "Broj testova n",
    algorithms: Sequence[str] | None = None,
    logx: bool = True,
    logy: bool = False,
    note: str | None = None,
    spread: str = "band",
) -> None:
    """Plot the mean of ``value`` per ``x`` for each algorithm and its min-max range.

    Args:
        results: One row per (instance, algorithm) with columns ``algorithm``,
            ``x`` and ``value``. Rows where ``value`` is NaN are ignored.
        value: Column to plot.
        path: Output PNG file.
        title, ylabel, xlabel: Figure text.
        algorithms: Algorithms to include (default: all present), drawn in
            :data:`STYLES` order.
        logx, logy: Logarithmic axes.
        note: Small footnote under the plot (e.g. what the band shows).
        spread: How the min-max range is drawn: ``"band"`` (shaded area),
            ``"bars"`` (range bars, nudged apart per algorithm so they do not
            overlap) or ``"none"``.
    """
    data = results.dropna(subset=[value])
    present = set(data["algorithm"])
    chosen = [name for name in STYLES if name in present and (algorithms is None or name in algorithms)]

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    for position, name in enumerate(chosen):
        rows = data[data["algorithm"] == name].groupby(x)[value]
        mean, low, high = rows.mean(), rows.min(), rows.max()
        style = STYLES[name]
        xs = np.asarray(mean.index, dtype=float)
        if spread == "bars":
            # Nudge each algorithm sideways (multiplicatively on a log axis).
            offset = (position - (len(chosen) - 1) / 2) * 0.025
            xs = xs * 10**offset if logx else xs + offset * (xs.max() - xs.min() or 1)
            ax.vlines(xs, low, high, color=style["color"], linewidth=1.5, alpha=0.6)
        elif spread == "band":
            ax.fill_between(xs, low, high, color=style["color"], alpha=0.12, linewidth=0)
        ax.plot(
            xs,
            mean.values,
            label=name,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2,
            markersize=6,
            markeredgecolor="white" if style["marker"] not in "x+" else style["color"],
            markeredgewidth=1,
        )

    if logx:
        ax.set_xscale("log")
        ticks = sorted(data[x].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
    if logy:
        ax.set_yscale("log")

    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))

    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color=TEXT_SECONDARY, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
