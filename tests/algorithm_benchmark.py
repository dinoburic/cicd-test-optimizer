"""Benchmark on matrices with a planted, known optimum.

Construction of one instance with ``n`` tests (START = index 0):

1. generate ``n`` tests with ``src.generator`` (default catalogue);
2. fill the matrix with random background costs in ``[500, 1000]``;
3. pick a random order of the tests and plant the path
   ``START -> t1 -> ... -> tn``: its edges get the real transition costs
   between the tests' configurations (in both directions) and the edges
   between START and the path ends cost 0.

Why the planted path is optimal: every other route uses at least ``m >= 1``
background edges (cost >= 500 each) and can avoid at most ``m + 1`` planted
edges, each worth at most the largest transition cost (93 with the default
catalogue), so it costs at least ``500m - 93(m + 1) > 0`` more. Held-Karp
confirms this on every instance with ``n <= 20``.

Grouping (``src.models.grouping``) does not apply here: the background costs
are not derived from configurations, so tests with identical configurations
are not 0 apart and every algorithm runs on the full matrix.

Outputs (git-ignored):

- ``results/tables/benchmark_known_optimum.csv``;
- ``results/figures/known_optimum_<metric>.png``.

Run from the repository root::

    python -m tests.algorithm_benchmark
    python -m tests.algorithm_benchmark --sizes 10 50 --seeds 3
"""

from __future__ import annotations

import argparse
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.visualization import plot_metric
from src.algorithms.held_karp import held_karp
from src.algorithms.nearest_neighbour import nearest_neighbour
from src.algorithms.or_opt import or_opt
from src.algorithms.simulated_annealing import simulated_annealing
from src.algorithms.two_opt import two_opt
from src.generator.instance_generator import generate_test_suite
from src.models.cost_matrix import build_cost_matrix
from src.utils.route_utils import route_cost

DEFAULT_SIZES = [10, 20, 50, 100, 200, 500]
DEFAULT_SEEDS = 5
HELD_KARP_MAX_TESTS = 20
BACKGROUND_COST = (500, 1000)

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"


def create_benchmark_scenario(n: int, seed: int) -> tuple[np.ndarray, float, list[int]]:
    """Return ``(matrix, optimal_cost, optimal_route)`` with a planted optimum."""
    rng = random.Random(seed)
    tests = generate_test_suite(n, rng=rng)
    transitions, _ = build_cost_matrix(tests)

    background = np.random.default_rng(seed)
    matrix = background.integers(*BACKGROUND_COST, size=(n + 1, n + 1), endpoint=True).astype(float)
    np.fill_diagonal(matrix, 0)

    order = list(range(1, n + 1))
    rng.shuffle(order)
    route = [0, *order]
    for u, v in zip(route, route[1:]):
        cost = 0.0 if u == 0 else transitions[u, v]
        matrix[u, v] = matrix[v, u] = cost
    matrix[order[-1], 0] = matrix[0, order[-1]] = 0.0  # close the planted cycle via START

    return matrix, route_cost(route, matrix), route


def run_instance(n: int, seed: int) -> list[dict]:
    matrix, optimum, _ = create_benchmark_scenario(n, seed)
    start_route = nearest_neighbour(matrix).route

    runs = [
        ("Nearest Neighbour", lambda: nearest_neighbour(matrix)),
        ("2-opt", lambda: two_opt(matrix, start_route)),
        ("Or-opt", lambda: or_opt(matrix, start_route)),
        ("Simulirano kaljenje", lambda: simulated_annealing(matrix, start_route, seed=seed)),
    ]
    if n <= HELD_KARP_MAX_TESTS:
        runs.append(("Held–Karp", lambda: held_karp(matrix)))

    rows = []
    for name, run in runs:
        started = time.perf_counter()
        result = run()
        elapsed = time.perf_counter() - started
        if result.cost < optimum - 1e-9:
            raise AssertionError(f"{name} beat the planted optimum on n={n} seed={seed}")
        if name == "Held–Karp" and not np.isclose(result.cost, optimum):
            raise AssertionError(f"planted route is not optimal on n={n} seed={seed}")
        rows.append(
            {
                "n": n,
                "seed": seed,
                "algorithm": name,
                "cost": result.cost,
                "optimum": optimum,
                "gap_pct": 100 * (result.cost - optimum) / optimum if optimum else np.nan,
                "time_s": elapsed,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="seeds 0..SEEDS-1 per size")
    args = parser.parse_args()

    rows = []
    for n in args.sizes:
        for seed in range(args.seeds):
            rows += run_instance(n, seed)
        print(f"n={n:<4} done")
    results = pd.DataFrame(rows)

    TABLES.mkdir(parents=True, exist_ok=True)
    table = TABLES / "benchmark_known_optimum.csv"
    results.to_csv(table, index=False)
    summary = (
        results.groupby(["n", "algorithm"], sort=False)
        .agg(gap_pct=("gap_pct", "mean"), max_gap_pct=("gap_pct", "max"),
             time_ms=("time_s", lambda t: 1000 * t.mean()))
        .round(2)
    )
    summary.to_csv(TABLES / "benchmark_known_optimum_summary.csv")
    with pd.option_context("display.width", 140, "display.max_rows", 200):
        print(summary)
    print(f"\nPython {platform.python_version()} on {platform.platform()} ({platform.processor()})")
    print(f"Results: {table.relative_to(ROOT)}")

    note = f"Tačka: prosjek preko {args.seeds} seedova; linija/pojas: min–max."
    figures = [
        (
            "known_optimum_gap.png", "gap_pct",
            "Odstupanje od poznatog optimuma — matrica sa zasađenom rutom",
            "Gap (%)", False, "bars",
            ["Nearest Neighbour", "2-opt", "Or-opt", "Simulirano kaljenje"],
        ),
        (
            "known_optimum_vrijeme.png", "time_s",
            "Vrijeme izvršavanja algoritma — matrica sa zasađenom rutom",
            "Vrijeme (s, log)", True, "band", None,
        ),
    ]
    for filename, value, title, ylabel, logy, spread, algorithms in figures:
        path = FIGURES / filename
        plot_metric(
            results, value, path, title=title, ylabel=ylabel, logy=logy,
            spread=spread, algorithms=algorithms, note=note,
        )
        print(f"Figure:  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
