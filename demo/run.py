"""End-to-end Docker demo: measured costs -> optimal order -> real runs.

Steps:

1. Load the measured setup/teardown medians of the services
   (``python -m demo.measure`` writes them; ``--measure N`` re-measures first).
2. Collect the demo suite (``demo/suite``) and the services of every test.
3. Build the cost matrix in **seconds** with the project's model
   (``src.models.cost_matrix``) and run every algorithm: baselines on the full
   matrix, optimizers on the grouped matrix (as in the benchmarks).
4. Execute the suite with pytest in the selected orders, with real Docker
   environment switches (``demo.env_plugin``), ``--repeat`` times each.
5. Compare the switching time predicted by the model with the measured one and
   write tables, a Markdown summary and figures.

Outputs (git-ignored): ``results/tables/demo_*`` and ``results/figures/demo_*``.

Run from the repository root::

    python -m demo.run
    python -m demo.run --execute original held_karp --repeat 3
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from demo import measure, plots
from src.algorithms.baseline import original_order, random_order
from src.algorithms.held_karp import held_karp
from src.algorithms.nearest_neighbour import nearest_neighbour
from src.algorithms.or_opt import or_opt
from src.algorithms.simulated_annealing import simulated_annealing
from src.algorithms.two_opt import two_opt
from src.models.cost_matrix import build_cost_matrix
from src.models.grouping import build_grouped_cost_matrix, expand_route
from src.utils.route_utils import route_cost

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "demo" / "suite"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

ORDERS = {
    "original": "Originalni redoslijed",
    "random": "Slučajni redoslijed",
    "nearest_neighbour": "Nearest Neighbour",
    "two_opt": "2-opt",
    "or_opt": "Or-opt",
    "simulated_annealing": "Simulirano kaljenje",
    "held_karp": "Held–Karp",
}
DEFAULT_EXECUTE = ["original", "random", "nearest_neighbour", "held_karp"]


def collect_tests() -> list[dict]:
    """Return the suite's tests in original order, as model ``TestCase`` dicts."""
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "tests.json"
        _pytest("--collect-only", "-q", "--collect-services", str(output))
        collected = json.loads(output.read_text())
    return [
        {"id": test["nodeid"], "type": test["nodeid"].split("::")[0], "components": set(test["services"])}
        for test in collected
    ]


def optimize(tests: list[dict], costs: dict, seed: int) -> dict[str, list[int]]:
    """Return a route over the full matrix for every algorithm."""
    full, _ = build_cost_matrix(tests, costs)
    grouped, nodes = build_grouped_cost_matrix(tests, costs)
    start = nearest_neighbour(grouped).route
    grouped_results = {
        "nearest_neighbour": nearest_neighbour(grouped),
        "two_opt": two_opt(grouped, start),
        "or_opt": or_opt(grouped, start),
        "simulated_annealing": simulated_annealing(grouped, start, seed=seed),
        "held_karp": held_karp(grouped),
    }
    routes = {
        "original": original_order(full).route,
        "random": random_order(full, seed=seed).route,
    }
    routes |= {name: expand_route(result.route, nodes) for name, result in grouped_results.items()}
    return routes


def _pytest(*args: str) -> None:
    command = [sys.executable, "-m", "pytest", str(SUITE.relative_to(ROOT)), "-p", "no:cacheprovider", *args]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                               env=os.environ | {"PYTHONPATH": str(ROOT)})
    if completed.returncode != 0:  # failed tests, collection or usage errors
        sys.stdout.write(completed.stdout[-4000:])
        sys.stderr.write(completed.stderr[-4000:])
        raise RuntimeError(f"pytest exited with code {completed.returncode}")


def execute(name: str, route: list[int], tests: list[dict], repetition: int) -> dict:
    """Run the suite in the order of ``route`` and return its timeline."""
    order = [tests[node - 1]["id"] for node in route[1:]]
    TABLES.mkdir(parents=True, exist_ok=True)
    order_file = TABLES / f"demo_order_{name}.json"
    timeline_file = TABLES / f"demo_timeline_{name}_{repetition}.json"
    order_file.write_text(json.dumps(order, indent=2) + "\n")
    _pytest("-q", "--order-file", str(order_file), "--timeline", str(timeline_file))
    timeline = json.loads(timeline_file.read_text())
    if timeline["summary"]["failed"]:
        raise RuntimeError(f"{timeline['summary']['failed']} test(s) failed in order {name!r}")
    return timeline


def tests_phrase(count: int) -> str:
    """``"24 testa"``, ``"25 testova"``, ``"21 test"`` (Bosnian plural forms)."""
    if count % 10 == 1 and count % 100 != 11:
        return f"{count} test"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return f"{count} testa"
    return f"{count} testova"


def summary_markdown(table: pd.DataFrame, meta: dict, repeat: int, num_tests: int) -> str:
    lines = [
        "## Docker demo: redoslijed testova i promjene okruženja",
        "",
        f"{tests_phrase(num_tests)}, {len(meta.get('images', {})) or '?'} servisa (Docker), troškovi servisa izmjereni "
        f"({meta.get('repetitions', '?')} ponavljanja, medijan) na: {meta.get('platform', '?')}, "
        f"Docker {meta.get('docker_server', '?')}. Svaki redoslijed izvršen {repeat}×.",
        "",
        "| Redoslijed | Predviđeno (s) | Izmjereno (s) | Ušteda vs. originalni | Greška modela |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in table.itertuples():
        executed = pd.notna(row.actual_s)
        lines.append(
            f"| {row.label} | {row.predicted_s:.1f} | "
            + (f"{row.actual_s:.1f} | {row.actual_saving_pct:.0f} % | {row.model_error_pct:+.1f} % |"
               if executed else "— | — | — |")
        )
    lines += ["", "Vrijeme = samo promjene okruženja (setup + teardown između testova); "
              "završno gašenje servisa nije uključeno, kao ni u modelu."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--costs", type=Path, default=measure.DEFAULT_OUTPUT)
    parser.add_argument("--measure", type=int, metavar="N",
                        help="measure service costs first, with N repetitions")
    parser.add_argument("--execute", nargs="+", choices=list(ORDERS), default=DEFAULT_EXECUTE)
    parser.add_argument("--repeat", type=int, default=1, help="runs per executed order")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.measure:
        subprocess.run([sys.executable, "-m", "demo.measure", "--repetitions", str(args.measure),
                        "--output", str(args.costs)], cwd=ROOT, check=True)
    costs = measure.load_costs(args.costs)
    measured = json.loads(args.costs.read_text())
    meta = measured["meta"]
    plots.service_costs(
        measured["services"], FIGURES / "demo_troskovi_servisa.png",
        "Izmjereni troškovi servisa u Dockeru",
        f"{meta['repetitions']} mjerenja po servisu (tačke). Setup = docker run do prvog "
        "uspješnog zahtjeva klijenta; teardown = docker stop + docker rm.",
    )

    tests = collect_tests()
    full, _ = build_cost_matrix(tests, costs)
    routes = optimize(tests, costs, args.seed)
    print(f"{len(tests)} tests, {len({frozenset(t['components']) for t in tests})} configurations")
    for name, route in routes.items():
        print(f"  predicted {ORDERS[name]:<22} {route_cost(route, full):7.2f} s")

    timelines: dict[str, list[dict]] = {}
    for name in args.execute:
        timelines[name] = []
        for repetition in range(args.repeat):
            timeline = execute(name, routes[name], tests, repetition)
            timelines[name].append(timeline)
            s = timeline["summary"]
            print(f"  executed  {ORDERS[name]:<22} {s['switching_s']:7.2f} s switching, "
                  f"{s['total_s']:6.1f} s total ({s['passed']} passed)")

    rows = []
    for name, route in routes.items():
        runs = timelines.get(name, [])
        actual = [run["summary"]["switching_s"] for run in runs]
        rows.append({
            "order": name,
            "label": ORDERS[name],
            "predicted_s": route_cost(route, full),
            "actual_s": statistics.mean(actual) if actual else float("nan"),
            "actual_min_s": min(actual) if actual else float("nan"),
            "actual_max_s": max(actual) if actual else float("nan"),
            "total_s": statistics.mean(r["summary"]["total_s"] for r in runs) if runs else float("nan"),
            "tests_s": statistics.mean(r["summary"]["tests_s"] for r in runs) if runs else float("nan"),
            "runs": len(runs),
        })
    table = pd.DataFrame(rows)
    original = table.loc[table["order"] == "original"].iloc[0]
    table["predicted_saving_pct"] = 100 * (1 - table["predicted_s"] / original["predicted_s"])
    table["actual_saving_pct"] = 100 * (1 - table["actual_s"] / original["actual_s"])
    table["model_error_pct"] = 100 * (table["actual_s"] - table["predicted_s"]) / table["predicted_s"]

    TABLES.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(TABLES / "demo_results.csv", index=False)
    markdown = summary_markdown(table, meta, args.repeat, len(tests))
    (TABLES / "demo_summary.md").write_text(markdown)
    print("\n" + markdown)

    executed = [row for row in rows if row["runs"]]
    plots.predicted_vs_actual(
        executed, FIGURES / "demo_predvidjeno_vs_izmjereno.png",
        "Vrijeme promjena okruženja: model vs. stvarno izvršavanje",
    )
    best = min((name for name in args.execute if name != "original"),
               key=lambda name: table.loc[table["order"] == name, "actual_s"].iloc[0], default=None)
    shown = {ORDERS["original"]: timelines["original"][0]} if "original" in timelines else {}
    if best:
        shown[ORDERS[best]] = timelines[best][0]
    plots.gantt(shown, FIGURES / "demo_gantt.png", f"Okruženja tokom izvršavanja: {tests_phrase(len(tests))} (Docker)")
    print(f"Figures: {FIGURES.relative_to(ROOT)}/demo_*.png, tables: {TABLES.relative_to(ROOT)}/demo_*")


if __name__ == "__main__":
    main()
