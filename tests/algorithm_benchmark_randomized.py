"""Benchmark on generator instances (optimum unknown up front).

For every catalogue, size ``n`` and seed:

1. generate a test suite with ``src.generator`` and build the full
   ``(n+1) x (n+1)`` cost matrix;
2. group tests with identical configurations (``src.models.grouping``), which
   gives ``k + 1`` nodes with ``k`` = number of distinct configurations;
3. run the baselines (original and random order) on the **full** matrix, and
   every optimizer (NN, 2-opt, Or-opt, SA, Held-Karp) on the **grouped**
   matrix; grouped routes are expanded back to individual tests and every
   cost is recomputed on the full matrix;
4. Held-Karp runs whenever ``k <= HELD_KARP_MAX_NODES``; its cost is the exact
   optimum of the instance (grouping does not change the optimum), so the gap
   of the other algorithms is a true optimality gap.

Times are wall-clock times of the algorithm on the grouped matrix; the time
needed to group the tests is recorded separately (``grouping_time_s``).

Outputs (git-ignored):

- ``results/tables/benchmark_generator.csv`` - one row per instance and algorithm;
- ``results/figures/generator_<catalogue>_<metric>.png``.

Run from the repository root::

    python -m tests.algorithm_benchmark_randomized
    python -m tests.algorithm_benchmark_randomized --sizes 10 50 100 --seeds 3

All costs are synthetic, abstract units.
"""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.visualization import plot_metric
from src.algorithms.baseline import original_order, random_order
from src.algorithms.held_karp import held_karp
from src.algorithms.nearest_neighbour import nearest_neighbour
from src.algorithms.or_opt import or_opt
from src.algorithms.simulated_annealing import simulated_annealing
from src.algorithms.two_opt import two_opt
from src.generator.instance_generator import generate_test_suite
from src.generator.services import (
    DEFAULT_SERVICES,
    DEFAULT_TEST_PROFILES,
    EXTENDED_SERVICES,
    EXTENDED_TEST_PROFILES,
)
from src.models.cost_matrix import build_cost_matrix
from src.models.grouping import build_grouped_cost_matrix, expand_route
from src.utils.route_utils import route_cost

CATALOGUES = {
    "osnovni": (DEFAULT_SERVICES, DEFAULT_TEST_PROFILES),
    "prosireni": (EXTENDED_SERVICES, EXTENDED_TEST_PROFILES),
}
CATALOGUE_TITLES = {
    "osnovni": "osnovni katalog (6 servisa)",
    "prosireni": "prošireni katalog (11 servisa)",
}
DEFAULT_SIZES = [10, 20, 50, 100, 200, 500]
DEFAULT_SEEDS = 10
HELD_KARP_MAX_NODES = 20
"""Held-Karp runs when the grouped instance has at most this many test nodes."""

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"


def run_instance(catalogue: str, n: int, seed: int) -> list[dict]:
    """Run every algorithm on one generated instance and return result rows."""
    services, profiles = CATALOGUES[catalogue]
    tests = generate_test_suite(n, seed=seed, profiles=profiles)
    full, _ = build_cost_matrix(tests, services)

    started = time.perf_counter()
    grouped, nodes = build_grouped_cost_matrix(tests, services)
    grouping_time = time.perf_counter() - started
    groups = grouped.shape[0] - 1

    runs: list[tuple[str, bool, object]] = [
        ("Originalni redoslijed", False, lambda: original_order(full)),
        ("Slučajni redoslijed", False, lambda: random_order(full, seed=seed)),
    ]
    start_route = nearest_neighbour(grouped).route
    runs += [
        ("Nearest Neighbour", True, lambda: nearest_neighbour(grouped)),
        ("2-opt", True, lambda: two_opt(grouped, start_route)),
        ("Or-opt", True, lambda: or_opt(grouped, start_route)),
        ("Simulirano kaljenje", True, lambda: simulated_annealing(grouped, start_route, seed=seed)),
    ]
    if groups <= HELD_KARP_MAX_NODES:
        runs.append(("Held–Karp", True, lambda: held_karp(grouped)))

    rows = []
    for name, on_grouped, run in runs:
        started = time.perf_counter()
        result = run()
        elapsed = time.perf_counter() - started
        route = expand_route(result.route, nodes) if on_grouped else result.route
        cost = route_cost(route, full)
        if not np.isclose(cost, result.cost):
            raise AssertionError(f"{name}: grouped cost {result.cost} != full cost {cost}")
        rows.append(
            {
                "catalogue": catalogue,
                "n": n,
                "seed": seed,
                "groups": groups,
                "algorithm": name,
                "grouped": on_grouped,
                "cost": cost,
                "time_s": elapsed,
                "grouping_time_s": grouping_time if on_grouped else 0.0,
            }
        )

    original = rows[0]["cost"]
    optimum = next((row["cost"] for row in rows if row["algorithm"] == "Held–Karp"), None)
    for row in rows:
        row["improvement_pct"] = 100 * (original - row["cost"]) / original if original else np.nan
        row["gap_pct"] = (
            100 * (row["cost"] - optimum) / optimum if optimum else np.nan
        )
        if optimum is not None and row["cost"] < optimum - 1e-9:
            raise AssertionError(f"{row['algorithm']} beat the optimum on {catalogue} n={n} seed={seed}")
    return rows


def run(sizes: list[int], seeds: int, catalogues: list[str]) -> pd.DataFrame:
    rows = []
    for catalogue in catalogues:
        for n in sizes:
            for seed in range(seeds):
                rows += run_instance(catalogue, n, seed)
            groups = [row["groups"] for row in rows if row["catalogue"] == catalogue and row["n"] == n]
            print(f"{catalogue:>9}  n={n:<4} done  (distinct configurations k = {min(groups)}..{max(groups)})")
    return pd.DataFrame(rows)


def optimum_coverage(results: pd.DataFrame) -> str:
    """Describe for which sizes the optimum is known, e.g. ``"10, 20, 50 (6/10)"``."""
    parts = []
    for n, rows in results[results["algorithm"] == "Held–Karp"].groupby("n"):
        known = rows["seed"].nunique()
        total = results.loc[results["n"] == n, "seed"].nunique()
        parts.append(f"{n}" if known == total else f"{n} ({known}/{total} seedova)")
    return ", ".join(parts)


def without_partial_optimum(results: pd.DataFrame) -> pd.DataFrame:
    """Drop Held-Karp rows for sizes where it did not run on every seed.

    Its mean over only the instances with few configurations would be compared
    with means over all instances and look better than it is.
    """
    optimum = results["algorithm"] == "Held–Karp"
    runs = results[optimum].groupby("n")["seed"].nunique()
    seeds = results.groupby("n")["seed"].nunique()
    complete = runs[runs == seeds.reindex(runs.index)].index
    return results[~optimum | results["n"].isin(complete)]


def plot(results: pd.DataFrame, seeds: int) -> list[Path]:
    paths = []
    band = f"Linija: prosjek preko {seeds} seedova; pojas: min–max."
    for catalogue in results["catalogue"].unique():
        data = results[results["catalogue"] == catalogue]
        comparable = without_partial_optimum(data)
        suffix = CATALOGUE_TITLES[catalogue]
        name = f"generator_{catalogue}"

        path = FIGURES / f"{name}_trosak.png"
        plot_metric(
            comparable, "cost", path,
            title=f"Ukupni trošak promjena okruženja — {suffix}",
            ylabel="Trošak (apstraktne jedinice, log)", logy=True, note=band,
        )
        paths.append(path)

        path = FIGURES / f"{name}_usteda.png"
        plot_metric(
            comparable, "improvement_pct", path,
            title=f"Ušteda u odnosu na originalni redoslijed — {suffix}",
            ylabel="Ušteda (%)", note=band,
            algorithms=[a for a in data["algorithm"].unique() if a != "Originalni redoslijed"],
        )
        paths.append(path)

        if data["gap_pct"].notna().any():
            path = FIGURES / f"{name}_gap.png"
            plot_metric(
                data, "gap_pct", path,
                title=f"Odstupanje od optimuma (Held–Karp) — {suffix}",
                ylabel="Gap (%)",
                algorithms=["Nearest Neighbour", "2-opt", "Or-opt", "Simulirano kaljenje"],
                spread="bars",
                note=(
                    "Tačka: prosjek; linija: min–max preko instanci s poznatim optimumom. "
                    f"Optimum poznat za n = {optimum_coverage(data)}."
                ),
            )
            paths.append(path)

        path = FIGURES / f"{name}_vrijeme.png"
        plot_metric(
            comparable, "time_s", path,
            title=f"Vrijeme izvršavanja algoritma (grupisana matrica) — {suffix}",
            ylabel="Vrijeme (s, log)", logy=True, note=band,
            algorithms=["Nearest Neighbour", "2-opt", "Or-opt", "Simulirano kaljenje", "Held–Karp"],
        )
        paths.append(path)
    return paths


def summary(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby(["catalogue", "n", "algorithm"], sort=False)
        .agg(
            k=("groups", "mean"),
            cost=("cost", "mean"),
            improvement_pct=("improvement_pct", "mean"),
            gap_pct=("gap_pct", "mean"),
            time_ms=("time_s", lambda t: 1000 * t.mean()),
        )
        .round(2)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="seeds 0..SEEDS-1 per size")
    parser.add_argument("--catalogues", nargs="+", choices=list(CATALOGUES), default=list(CATALOGUES))
    args = parser.parse_args()

    results = run(args.sizes, args.seeds, args.catalogues)
    TABLES.mkdir(parents=True, exist_ok=True)
    table = TABLES / "benchmark_generator.csv"
    results.to_csv(table, index=False)
    summary(results).to_csv(TABLES / "benchmark_generator_summary.csv")

    with pd.option_context("display.width", 140, "display.max_rows", 200):
        print(summary(results))
    print(f"\nPython {platform.python_version()} on {platform.platform()} ({platform.processor()})")
    print(f"Results: {table.relative_to(ROOT)}")
    for path in plot(results, args.seeds):
        print(f"Figure:  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
