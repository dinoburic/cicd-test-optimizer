"""Additional analyses for the report.

1. Grouped baseline: tests grouped by configuration, groups run in the order
   of their first appearance, without any TSP optimization. Separates the
   saving that comes from grouping alone from the extra saving of the
   optimizers. Run on the generator instances (both catalogues, same sizes and
   seeds as ``tests.algorithm_benchmark_randomized``) and on the Docker demo
   suite with the measured service costs.
2. Degree of asymmetry: the extended catalogue with the setup:teardown ratio
   of every service set to 1:1, 2:1, 5:1 and 10:1 while ``setup + teardown``
   stays the same, so only the asymmetry changes. Gaps of the heuristics are
   measured against the Held-Karp optimum.
3. Potential decomposition: checks numerically that
   ``c(i, j) = (d(i, j) + phi(S_j) - phi(S_i)) / 2`` with the symmetric
   ``d(i, j) = sum of (setup + teardown) over the symmetric difference`` and
   ``phi(S) = sum of (setup - teardown) over S``.

Outputs (git-ignored): ``results/tables/extra_grouped_baseline.csv`` and
``results/tables/extra_asymmetry.csv``.

Run from the repository root::

    python -m experiments.extra_analysis
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.algorithms.baseline import original_order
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

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
CATALOGUES = {
    "osnovni": (DEFAULT_SERVICES, DEFAULT_TEST_PROFILES),
    "prosireni": (EXTENDED_SERVICES, EXTENDED_TEST_PROFILES),
}
SIZES = [10, 20, 50, 100, 200, 500]
SEEDS = 10
HELD_KARP_MAX_NODES = 20
RATIOS = [1, 2, 5, 10]


def best_cost(grouped: np.ndarray, seed: int) -> tuple[float, bool]:
    """Exact optimum when Held-Karp is feasible, else the best heuristic cost."""
    if grouped.shape[0] - 1 <= HELD_KARP_MAX_NODES:
        return held_karp(grouped).cost, True
    start = nearest_neighbour(grouped).route
    return min(two_opt(grouped, start).cost, or_opt(grouped, start).cost,
               simulated_annealing(grouped, start, seed=seed).cost), False


def grouped_baseline_generator() -> pd.DataFrame:
    rows = []
    for catalogue, (services, profiles) in CATALOGUES.items():
        for n in SIZES:
            for seed in range(SEEDS):
                tests = generate_test_suite(n, seed=seed, profiles=profiles)
                full, _ = build_cost_matrix(tests, services)
                grouped, nodes = build_grouped_cost_matrix(tests, services)
                original = original_order(full).cost
                first_appearance = expand_route(original_order(grouped).route, nodes)
                grouped_cost = route_cost(first_appearance, full)
                best, exact = best_cost(grouped, seed)
                rows.append({"catalogue": catalogue, "n": n, "seed": seed, "groups": grouped.shape[0] - 1,
                             "original": original, "grouped_baseline": grouped_cost, "best": best,
                             "best_is_optimum": exact})
    return pd.DataFrame(rows)


def grouped_baseline_demo() -> dict:
    costs = json.loads((ROOT / "datasets" / "real" / "measured_service_costs.json").read_text())["services"]
    costs = {name: {"setup": c["setup"], "teardown": c["teardown"]} for name, c in costs.items()}
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "tests.json"
        subprocess.run([sys.executable, "-m", "pytest", "demo/suite", "-p", "no:cacheprovider", "--collect-only",
                        "-q", "--collect-services", str(output)], cwd=ROOT, check=True, capture_output=True)
        collected = json.loads(output.read_text())
    tests = [{"id": t["nodeid"], "type": "demo", "components": set(t["services"])} for t in collected]
    full, _ = build_cost_matrix(tests, costs)
    grouped, nodes = build_grouped_cost_matrix(tests, costs)
    used = set().union(*(t["components"] for t in tests))
    return {
        "original": original_order(full).cost,
        "grouped_baseline": route_cost(expand_route(original_order(grouped).route, nodes), full),
        "optimum": held_karp(grouped).cost,
        "all_services_once": sum(costs[s]["setup"] for s in used),
    }


def scaled_catalogue(services: dict, ratio: float) -> dict:
    """Same ``setup + teardown`` per service, setup:teardown = ratio:1."""
    return {name: {"setup": (c["setup"] + c["teardown"]) * ratio / (ratio + 1),
                   "teardown": (c["setup"] + c["teardown"]) / (ratio + 1)}
            for name, c in services.items()}


def asymmetry(n: int = 20) -> pd.DataFrame:
    rows = []
    for ratio in RATIOS:
        services = scaled_catalogue(EXTENDED_SERVICES, ratio)
        for seed in range(SEEDS):
            tests = generate_test_suite(n, seed=seed, profiles=EXTENDED_TEST_PROFILES)
            grouped, _ = build_grouped_cost_matrix(tests, services)
            optimum = held_karp(grouped).cost
            start = nearest_neighbour(grouped).route
            results = {
                "Nearest Neighbour": nearest_neighbour(grouped).cost,
                "2-opt": two_opt(grouped, start).cost,
                "Or-opt": or_opt(grouped, start).cost,
                "Simulirano kaljenje": simulated_annealing(grouped, start, seed=seed).cost,
            }
            for name, cost in results.items():
                rows.append({"ratio": ratio, "seed": seed, "groups": grouped.shape[0] - 1, "algorithm": name,
                             "gap_pct": 100 * (cost - optimum) / optimum})
    return pd.DataFrame(rows)


def check_potential(samples: int = 20) -> float:
    """Largest deviation from the potential decomposition over random suites."""
    worst = 0.0
    for seed in range(samples):
        tests = generate_test_suite(30, seed=seed, profiles=EXTENDED_TEST_PROFILES)
        matrix, _ = build_cost_matrix(tests, EXTENDED_SERVICES)
        configs = [set()] + [set(t["components"]) for t in tests]
        w = {s: c["setup"] + c["teardown"] for s, c in EXTENDED_SERVICES.items()}
        phi = [sum(EXTENDED_SERVICES[s]["setup"] - EXTENDED_SERVICES[s]["teardown"] for s in S) for S in configs]
        for i, a in enumerate(configs):
            for j, b in enumerate(configs):
                d = sum(w[s] for s in a ^ b)
                worst = max(worst, abs(matrix[i, j] - (d + phi[j] - phi[i]) / 2))
    return worst


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    print(f"Potential decomposition, largest deviation: {check_potential():.2e}")

    demo = grouped_baseline_demo()
    print("Demo (predicted switching time, s):", {k: round(v, 2) for k, v in demo.items()})

    gen = grouped_baseline_generator()
    gen.to_csv(TABLES / "extra_grouped_baseline.csv", index=False)
    gen["saving_grouped_pct"] = 100 * (gen["original"] - gen["grouped_baseline"]) / gen["original"]
    gen["saving_best_pct"] = 100 * (gen["original"] - gen["best"]) / gen["original"]
    gen["best_vs_grouped_pct"] = 100 * (gen["grouped_baseline"] - gen["best"]) / gen["grouped_baseline"]
    summary = gen.groupby(["catalogue", "n"])[["groups", "saving_grouped_pct", "saving_best_pct",
                                                "best_vs_grouped_pct"]].mean().round(1)
    print(summary.to_string())
    print("min/max best_vs_grouped by catalogue:")
    print(gen.groupby("catalogue")["best_vs_grouped_pct"].agg(["min", "max"]).round(1).to_string())

    asym = asymmetry()
    asym.to_csv(TABLES / "extra_asymmetry.csv", index=False)
    table = asym.pivot_table(index="ratio", columns="algorithm", values="gap_pct", aggfunc=["mean", "max"]).round(2)
    print(table.to_string())


if __name__ == "__main__":
    main()
