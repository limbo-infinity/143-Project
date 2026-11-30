# GPU scheduling experiments

A standalone YAML-driven simulator for the CS/EE 143 proposal: determine when
scheduling reaches **70% effective GPU utilization** and measure queueing,
latency, throughput and resource overhead. No GPU hardware is required.

## Run

From this directory with Python 3.10+:

```bash
python3 -m pip install -r requirements.txt
python3 -m gpu_experiments validate configs/training_mixed.yaml
python3 -m gpu_experiments run configs/training_mixed.yaml --output results/my_mixed --plot
python3 -m gpu_experiments run configs/inference_chat.yaml --output results/my_inference --plot
python3 -m gpu_experiments suite studies/core.yaml --output results/my_core --plot
python3 -m gpu_experiments suite studies/sensitivity.yaml --output results/my_sensitivity --plot
python3 -m unittest discover -s tests -v
```

Choose a fresh output directory. Omit `--plot` if matplotlib is unavailable;
simulation requires only PyYAML. An optional isolated setup is `python3 -m venv
.venv` followed by `source .venv/bin/activate`. Installing with `python3 -m pip
install -e '.[plots]'` also provides the `gpu-experiments` command.

## Scenarios and actual policy selection

| YAML | Workload | Compared policies |
|---|---|---|
| `configs/training_small.yaml` | 100 one-GPU jobs, 2–10 min | FIFO, SJF, EASY backfill, LAS admission |
| `configs/training_large.yaml` | 100 four/eight-GPU jobs, 60–180 min | Same training policies |
| `configs/training_mixed.yaml` | Exactly 75 small and 25 large jobs | Same training policies |
| `configs/training_bursty.yaml` | Identical mixed jobs in ten-job bursts | Same training policies |
| `configs/training_heterogeneous.yaml` | One-GPU jobs with type-specific throughput | FIFO packing, Gavel-inspired greedy placement |
| `configs/inference_chat.yaml` | Short/long prompts, prefill/decode, KV budgets, token deadlines | FIFO, RAD-inspired, SLAI-inspired batching |
| `configs/database_analytics.yaml` | Concurrent memory-constrained GPU queries | FIFO, MultiQx-inspired memory admission |
| `configs/training_network.yaml` | Bursty gang jobs plus communication | FIFO, SJF, EASY, packed/spread placement |

The first four preserve `sources/gpu_scheduling_parameters.md` for job count,
arrivals, durations and GPU requests. Their 90% active-compute fraction is an
additional configurable assumption: the source sheet defines allocation, not
arithmetic activity. All other costs/profiles are also explicitly synthetic.

Policies are named directly in YAML; they execute different scheduling decisions.
The handoff intentionally defines simplified research mechanisms, not complete
paper reproductions. See [docs/ALGORITHMS.md](docs/ALGORITHMS.md) for scope.

`studies/core.yaml` runs all eight examples. `studies/sensitivity.yaml` changes
bandwidth, capacity and PUE in separate families and adds a fixed-horizon case.
See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) for custom jobs, schema and units.

## Outputs and interpretation

- `summary.csv`: one row per seed/policy, including both utilization metrics.
- `aggregated.csv`: per-policy mean, sample SD and range across seeds.
- `paired_differences.csv`: policy minus the first configured policy per seed.
- `input.yaml`, rerunnable `resolved_config.yaml`, JSON config and source snapshots.
- `seed_N/workload.json` / `.csv`: exact sampled jobs shared by all policies.
- `seed_N/POLICY/metrics.json`, `jobs.csv`, `timeline.csv`, `manifest.json` and
  mode-specific decisions/batches/tokens.
- `comparison.png` with `--plot`; utilization error bars show sample SD across seeds.

**Utilization** is allocated GPU-seconds divided by available GPU-seconds.
**Effective utilization** integrates modeled useful arithmetic-active GPU time
over the same denominator. Neither is measured SM utilization or MFU. Memory
occupancy is independent. The gap exposes modeled communication, launch overhead
and inactive compute. See [docs/MODEL_AND_METRICS.md](docs/MODEL_AND_METRICS.md).

Compare policies within a category using identical input. At fixed horizons,
latency statistics cover completed jobs only, so inspect unfinished counts and
completion fractions too. The target is measured, not guaranteed. Five-seed
summaries describe variability without claiming formal statistical confidence.

The project-root [AGENTS.md](../AGENTS.md) contains context, run commands,
extension instructions, invariants and remaining research work.

## Site A Reno and Site B Hohhot results

The uploaded facility and hardware profiles are integrated through a controlled
32-GPU partition comparison. See [the results](docs/DATACENTER_RESULTS.md) and
[the modeling assumptions](docs/DATACENTER_STUDY.md). Reproduce the site study with:

```bash
python3 -m gpu_experiments.site_study studies/datacenters.yaml --output results/datacenters_new
```
