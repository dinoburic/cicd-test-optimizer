"""Measure real setup and teardown times of the demo services.

Each service is measured on its own: after one discarded warm-up cycle,
``repetitions`` cycles of setup + teardown are timed (services in a shuffled
order per repetition, so slow drift of the machine does not favour one
service). The median of each operation is the cost used by the model; all
samples are kept for reporting the spread.

Output: a JSON file (default ``datasets/real/measured_service_costs.json``)::

    {
      "meta": {...machine, Docker version, date...},
      "services": {
        "PostgreSQL": {"setup": 0.87, "teardown": 0.26,
                       "setup_samples": [...], "teardown_samples": [...]},
        ...
      }
    }

Run from the repository root::

    python -m demo.measure --repetitions 10
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import random
import statistics
from collections.abc import Iterable
from pathlib import Path

from demo import services as docker_services
from src.generator.services import ServiceCost

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "datasets" / "real" / "measured_service_costs.json"


def measure(names: Iterable[str], repetitions: int, seed: int = 0) -> dict[str, dict]:
    """Return median and samples of setup/teardown seconds per service."""
    names = list(names)
    samples = {name: {"setup": [], "teardown": []} for name in names}
    rng = random.Random(seed)

    docker_services.remove_all()
    for name in names:  # warm-up: first start after a pull can be slower
        docker_services.setup(name)
        docker_services.teardown(name)

    for repetition in range(repetitions):
        order = names[:]
        rng.shuffle(order)
        for name in order:
            samples[name]["setup"].append(docker_services.setup(name))
            samples[name]["teardown"].append(docker_services.teardown(name))
        print(f"repetition {repetition + 1}/{repetitions} done")

    return {
        name: {
            "setup": round(statistics.median(values["setup"]), 3),
            "teardown": round(statistics.median(values["teardown"]), 3),
            "setup_samples": [round(value, 3) for value in values["setup"]],
            "teardown_samples": [round(value, 3) for value in values["teardown"]],
        }
        for name, values in samples.items()
    }


def environment_info() -> dict:
    docker_version = docker_services._docker("version", "--format", "{{.Server.Version}}")
    docker_cpus = docker_services._docker("info", "--format", "{{.NCPU}}")
    docker_memory = docker_services._docker("info", "--format", "{{.MemTotal}}")
    return {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "docker_server": docker_version,
        "docker_cpus": int(docker_cpus),
        "docker_memory_gb": round(int(docker_memory) / 2**30, 1),
        "images": {name: service.image for name, service in docker_services.SERVICES.items()},
        "setup_definition": "docker run until the first successful client request",
        "teardown_definition": f"docker stop -t {docker_services.STOP_TIMEOUT} + docker rm -v",
    }


def load_costs(path: Path = DEFAULT_OUTPUT) -> dict[str, ServiceCost]:
    """Load measured medians in the ``ServiceCost`` format of the model."""
    data = json.loads(Path(path).read_text())
    return {
        name: {"setup": values["setup"], "teardown": values["teardown"]}
        for name, values in data["services"].items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--services", nargs="+", choices=list(docker_services.SERVICES),
                        default=list(docker_services.SERVICES))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    docker_services.pull_images(args.services)
    try:
        results = measure(args.services, args.repetitions, args.seed)
    finally:
        docker_services.remove_all()

    meta = environment_info() | {"repetitions": args.repetitions}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"meta": meta, "services": results}, indent=2) + "\n")

    print(f"\n{'service':<11}{'setup (s)':>10}{'teardown (s)':>14}")
    for name, values in results.items():
        print(f"{name:<11}{values['setup']:>10.2f}{values['teardown']:>14.2f}")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
