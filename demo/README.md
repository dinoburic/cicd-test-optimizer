# Docker demo: real setup/teardown and real test runs

The demo checks the model on real infrastructure. Every service of the model
runs as a Docker container, a small pytest suite really uses those services,
and the suite is executed in different orders while every environment switch
is timed.

| Service | Image | Host port |
|---|---|---|
| PostgreSQL | `postgres:16` | 55432 |
| MySQL | `mysql:8.0` | 53306 |
| Redis | `redis:7-alpine` | 56379 |
| Kafka (KRaft, 1 node) | `apache/kafka:3.9.0` | 59092 |
| RabbitMQ | `rabbitmq:3.13-alpine` | 55672 |

Ports are bound to 127.0.0.1 and are not the defaults, so local installations
are not disturbed. Only containers named `cicd-demo-*` are created or removed.

## Definitions

- **setup** = `docker run` until the service answers a real client request from
  the host (`SELECT 1`, `PING`, Kafka metadata, AMQP connection). Image pulls
  are done beforehand and never timed.
- **teardown** = `docker stop` (graceful) + `docker rm -v`.
- Each setup starts a fresh container (fresh state, as in an isolated CI job).
- Between two tests the plugin tears down the services the next test does not
  need and sets up the missing ones, one after another, exactly as the cost
  model assumes. Services still running after the last test are stopped in a
  separate *cleanup* phase that the open-path model does not count.

## Files

| File | Purpose |
|---|---|
| `services.py` | service catalogue, readiness probes, timed setup/teardown |
| `measure.py` | measures setup/teardown medians → `datasets/real/measured_service_costs.json` |
| `suite/` | 24 tests in 6 feature modules (13 distinct configurations); file order = original order |
| `env_plugin.py` | pytest plugin: run in a given order, switch environments, write a timeline |
| `run.py` | end to end: costs → matrix in seconds → algorithms → real runs → tables and figures |
| `plots.py` | Gantt chart, predicted vs measured, measured service costs |

## Running

Requires Docker and, in addition to `../requirements.txt`:

```bash
pip install -r demo/requirements.txt
```

From the repository root:

```bash
python -m demo.measure --repetitions 10   # measure service costs (~3 min)
python -m demo.run --repeat 3             # optimize and run 4 orders × 3 (~8 min)
python -m demo.run --execute original held_karp   # quick live demo (~1 min)
```

Outputs (git-ignored): `results/tables/demo_*` (CSV, timelines, Markdown summary)
and `results/figures/demo_*.png`.

The suite can also be run by hand in any order:

```bash
pytest demo/suite --order-file results/tables/demo_order_held_karp.json --timeline timeline.json
```

A plain `pytest` from the repository root runs only the unit tests
(`pytest.ini`: `testpaths = tests`), so it never needs Docker.

## CI

`.github/workflows/demo.yml` runs the unit tests and then the demo on a GitHub
runner: it measures the services on the runner, picks the order with the
optimizers, runs the suite in the original, Nearest Neighbour and optimal
orders, and publishes the summary table in the job summary (figures and tables
as an artifact).

## Assumptions and limitations

- Setups and teardowns run sequentially, so their costs add up as in the model;
  parallel start-up would be faster but is outside the model.
- A test without services has the empty configuration, so all services are
  stopped before it (as in the model). Treating such tests as "any
  environment" would save more and is a possible extension.
- Measured times depend on the machine and Docker version; the measurement
  file records both. Results from the demo are real measurements and are
  reported separately from the synthetic benchmark results.
