"""Figures of the Docker demo: environment Gantt chart and predicted vs actual time."""

from __future__ import annotations

from pathlib import Path

from experiments.visualization import GRID, STYLES, TEXT_PRIMARY, TEXT_SECONDARY

import matplotlib.pyplot as plt  # noqa: E402  (backend set by experiments.visualization)
import numpy as np  # noqa: E402

SERVICE_COLORS = {
    "PostgreSQL": "#257de0",
    "MySQL": "#f47230",
    "Redis": "#00b894",
    "Kafka": "#f2a600",
    "RabbitMQ": "#6a4ce2",
}
"""Fixed colour per service (validated categorical palette); rows are labelled too."""
TEST_COLOR = "#9c9c9c"


def _style_axes(ax) -> None:
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def gantt(timelines: dict[str, dict], path: Path, title: str) -> None:
    """One panel per run: when each service is starting, running, stopping.

    Args:
        timelines: ``{label: timeline}`` as written by ``demo.env_plugin``.
    """
    services = list(SERVICE_COLORS)
    rows = [*services, "Testovi"]
    end = max(e["end"] for t in timelines.values() for e in t["events"])

    fig, axes = plt.subplots(len(timelines), 1, figsize=(10, 1.0 + 2.1 * len(timelines)),
                             dpi=200, sharex=True, squeeze=False)
    for ax, (label, timeline) in zip(axes[:, 0], timelines.items()):
        events = timeline["events"]
        for row, name in enumerate(services):
            color = SERVICE_COLORS[name]
            setups = [e for e in events if e["kind"] == "setup" and e["name"] == name]
            teardowns = [e for e in events if e["kind"] == "teardown" and e["name"] == name]
            for up, down in zip(setups, teardowns):
                ax.broken_barh([(up["end"], down["start"] - up["end"])], (row - 0.3, 0.6),
                               facecolors=color, alpha=0.25, linewidth=0)
            ax.broken_barh([(e["start"], e["end"] - e["start"]) for e in setups],
                           (row - 0.3, 0.6), facecolors=color, linewidth=0)
            ax.broken_barh([(e["start"], e["end"] - e["start"]) for e in teardowns],
                           (row - 0.3, 0.6), facecolors="white", edgecolors=color,
                           hatch="////", linewidth=0.8)
        tests = [(e["start"], max(e["end"] - e["start"], end / 800)) for e in events if e["kind"] == "test"]
        ax.broken_barh(tests, (len(services) - 0.3, 0.6), facecolors=TEST_COLOR, linewidth=0)

        summary = timeline["summary"]
        ax.set_title(
            f"{label}: promjene okruženja {summary['switching_s']:.1f} s, "
            f"ukupno {summary['total_s']:.1f} s",
            loc="left", fontsize=10, color=TEXT_PRIMARY,
        )
        ax.set_yticks(range(len(rows)), rows)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        _style_axes(ax)

    axes[-1, 0].set_xlabel("Vrijeme od početka izvršavanja (s)", color=TEXT_SECONDARY)
    axes[-1, 0].set_xlim(0, end * 1.01)
    legend = [
        plt.Rectangle((0, 0), 1, 1, facecolor=TEXT_SECONDARY, label="setup (pokretanje)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=TEXT_SECONDARY, alpha=0.25, label="servis radi"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=TEXT_SECONDARY, hatch="////",
                      label="teardown (gašenje)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=TEST_COLOR, label="izvršavanje testa"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def predicted_vs_actual(rows: list[dict], path: Path, title: str) -> None:
    """Bars of predicted vs measured switching time for every executed order.

    Args:
        rows: dicts with ``label``, ``predicted_s``, ``actual_s``, ``actual_min_s``,
            ``actual_max_s``.
    """
    labels = [row["label"] for row in rows]
    x = np.arange(len(rows))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    predicted = [row["predicted_s"] for row in rows]
    actual = [row["actual_s"] for row in rows]
    errors = [[row["actual_s"] - row["actual_min_s"] for row in rows],
              [row["actual_max_s"] - row["actual_s"] for row in rows]]
    colors = [STYLES.get(label, {"color": TEXT_SECONDARY})["color"] for label in labels]

    ax.bar(x - width / 2 - 0.01, predicted, width, color="white", edgecolor=colors, hatch="////",
           linewidth=1.2, label="predviđeno modelom (izmjereni troškovi servisa)")
    ax.bar(x + width / 2 + 0.01, actual, width, color=colors, label="izmjereno pri izvršavanju")
    ax.errorbar(x + width / 2 + 0.01, actual, yerr=errors, fmt="none", ecolor=TEXT_PRIMARY,
                elinewidth=1, capsize=3)
    for xi, value in zip(x, predicted):
        ax.text(xi - width / 2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8,
                color=TEXT_SECONDARY)
    for xi, value, high in zip(x, actual, errors[1]):
        ax.text(xi + width / 2, value + high, f"{value:.1f}", ha="center", va="bottom", fontsize=8,
                color=TEXT_PRIMARY)

    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Vrijeme promjena okruženja (s)", color=TEXT_SECONDARY)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    _style_axes(ax)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.grid(False, axis="x")
    legend = [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=TEXT_SECONDARY, hatch="////",
                      label="predviđeno modelom"),
        plt.Rectangle((0, 0), 1, 1, facecolor=TEXT_SECONDARY, label="izmjereno (min–max)"),
    ]
    ax.legend(handles=legend, frameon=False, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def service_costs(measured: dict, path: Path, title: str, note: str) -> None:
    """Measured setup and teardown time per service: median bars plus every sample.

    Args:
        measured: ``services`` section of the file written by ``demo.measure``.
    """
    names = list(measured)
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    for offset, kind, label in ((-width / 2 - 0.01, "setup", "setup (pokretanje)"),
                                (width / 2 + 0.01, "teardown", "teardown (gašenje)")):
        for xi, name in zip(x, names):
            color = SERVICE_COLORS[name]
            median = measured[name][kind]
            if kind == "setup":
                ax.bar(xi + offset, median, width, color=color)
            else:
                ax.bar(xi + offset, median, width, color="white", edgecolor=color, hatch="////",
                       linewidth=1.2)
            samples = measured[name][f"{kind}_samples"]
            jitter = np.linspace(-width / 4, width / 4, len(samples))
            ax.scatter(xi + offset + jitter, samples, s=8, color=TEXT_PRIMARY, alpha=0.6,
                       linewidths=0, zorder=3)
            ax.text(xi + offset, max(median, max(samples)), f"{median:.2f}", ha="center",
                    va="bottom", fontsize=8, color=TEXT_PRIMARY)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("Vrijeme (s)", color=TEXT_SECONDARY)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    _style_axes(ax)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.grid(False, axis="x")
    legend = [
        plt.Rectangle((0, 0), 1, 1, facecolor=TEXT_SECONDARY, label="setup (medijan)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=TEXT_SECONDARY, hatch="////",
                      label="teardown (medijan)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3, color=TEXT_PRIMARY,
                   label="pojedinačna mjerenja"),
    ]
    ax.legend(handles=legend, frameon=False, fontsize=9)
    fig.text(0.01, 0.01, note, fontsize=8, color=TEXT_SECONDARY, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
