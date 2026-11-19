# YAML input and reproducible studies

Run commands from `actual experiments/`. Python 3.10+ and PyYAML are required;
matplotlib is needed only for `--plot`.

```bash
python3 -m pip install -r requirements.txt
python3 -m gpu_experiments validate configs/training_mixed.yaml
python3 -m gpu_experiments run configs/training_mixed.yaml --output results/my_mixed --plot
python3 -m gpu_experiments suite studies/core.yaml --output results/my_core --plot
python3 -m gpu_experiments suite studies/sensitivity.yaml --output results/my_sensitivity --plot
```

The output directory must be new or empty. Validation rejects duplicate YAML
keys, unknown fields, unsupported policy/workload combinations, invalid numeric
values, and infeasible GPU/memory requests. Values such as `NaN`, infinite rates,
fractional GPU counts and boolean values in numeric fields are invalid. Unknown
configuration fields are errors, not ignored settings.

## Top-level schema

| Key | Meaning and allowed values |
|---|---|
| `schema_version` | Required integer `1`. |
| `name` | Required nonempty experiment name. |
| `mode` | Required `training`, `inference`, or `database`. |
| `time_unit` | `seconds` or `minutes`; default `seconds`. |
| `seeds` | Unique nonnegative integers; default `[1, 2, 3, 4, 5]` for generated workloads. An explicit job trace uses exactly one seed; its default is `[1]`. |
| `sources` | Optional list of document paths relative to the input YAML. Each run copies these documents and records hashes. They establish provenance; they are not parsed into runtime parameters. |
| `cluster` | Required hardware, network and cooling mapping described below. |
| `simulation` | Optional observation window and target mapping. |
| `workload` | Required generated-workload mapping **or** `{jobs: [...]}`. These forms cannot be mixed. |
| `schedulers` | Required nonempty list of actual policy selectors. Every policy receives an independent copy of the same generated workload for each seed. |
| `model` | Mode-specific execution parameters. Training uses `{}`. |

The loader normalizes internal and output times to **seconds**. `time_unit`
converts arrival times, durations, duration ranges and quanta, mean arrival gaps,
burst intervals, horizon, TTFT/TBT SLOs, batch overhead and slack thresholds.
It does **not** convert fields with explicit physical units: `latency_us`, network
Gbit/s, rates ending in `_per_second`, per-type throughput in work/second,
`attained_service` in GPU-seconds, GB, watts, or dimensionless work/fractions.

## Hardware and observation window

`cluster.nodes` is a nonempty list. Memory is per GPU; it is never pooled across
devices to make an individual request fit.

| Node field | Meaning | Default |
|---|---|---|
| `id` | Unique nonempty node identifier | Required |
| `gpus` | Positive integer GPU slots on that node | Required |
| `type` | Type label used by throughput profiles | `generic` |
| `memory_gb` | Positive capacity of each GPU | `80` |
| `speed` | Positive relative compute speed | `1` |
| `idle_watts` | Nonnegative idle GPU power | `50` |
| `busy_watts` | GPU power when allocated; at least idle power | `300` |

`cluster.network` accepts `inter_node_gbps` (default `100`), `intra_node_gbps`
(`600`), `latency_us` (`5`) and boolean `contention` (`true`). Network parameters
affect training collective costs; serving and database modes do not simulate
network transfers. Both bandwidths must be positive; latency can be zero.

`cluster.cooling` accepts `pue` (default `1.2`, at least `1`) and `compute_factor`
(default `1`, strictly positive and at most `1`). PUE affects energy estimates
only. A reduced compute factor is an explicit synthetic throttling assumption.

`simulation.horizon` is `null` by default, which drains the workload. A positive
number sets a common observation cutoff in the selected input time unit.
`simulation.target_utilization` defaults to `0.70` and must be in `[0, 1]`.
Both allocation and effective target flags are output; the effective flag is the
proposal's principal criterion. A target does not change scheduler behavior.

## Policy selection

Each entry is `{name: ..., label: ..., placement: ..., options: {}}`. Only `name`
is required. Labels default to names and must be unique; use a label when comparing
the same algorithm with different placement. Nonempty `options` are currently
rejected because no per-policy option keys are implemented.

| Mode | `name` | Placement |
|---|---|---|
| Training | `fifo`, `sjf`, `easy_backfill`, `tiresias_las` | `pack` (default), `spread`, or `gavel_greedy` for profiled one-GPU jobs |
| Training | `gavel_greedy` | `gavel_greedy` only; this is the default for this name |
| Inference | `fifo`, `rad`, `slai` | Omit; normalized `pack` is only a schema placeholder |
| Database | `fifo`, `multiqx` | Omit; normalized `pack` is only a schema placeholder |

These selectors dispatch to implemented decisions. Research-inspired names have
the scope documented in [ALGORITHMS.md](ALGORITHMS.md). The same name `fifo` uses
the appropriate job, request-batch, or query-admission behavior for its mode.

## Generated workloads

All generators accept `generator`, positive integer `count`, and positive
`mean_interarrival`. Arrival gaps are exponential and the first arrival is zero,
except that `bursty` uses its deterministic burst clock. Its accepted
`mean_interarrival` is unused; change `burst_interval` to change burst load.
Attribute sampling and arrivals use separate deterministic random streams, so
changing arrival gaps does not change job attributes for a fixed seed.

| Generator | Additional fields |
|---|---|
| `small` | `small_duration`, `duration_quantum`, plus training common fields below |
| `large` | `large_duration`, `large_gpu_choices`, `duration_quantum`, plus training common fields |
| `mixed` | `small_count`, `small_duration`, `large_duration`, `large_gpu_choices`, `duration_quantum`, plus training common fields |
| `bursty` | Mixed fields plus positive integer `burst_size` and positive `burst_interval` |
| `heterogeneous_training` | `work`, `throughput_profiles`, `active_fraction`, `memory_gb` |
| `inference` | `prompt_tokens`, `output_tokens`, `memory_gb`, `ttft_slo`, `tbt_slo` |
| `database` | `duration`, `duration_quantum`, `weighted_memory`, `compute_fraction`, `active_fraction` |

The first four share `active_fraction` (default `0.9`, within `[0,1]`), per-GPU
`memory_gb` (`16`), `communication_gb` (`0`) and integer `collective_steps` (`0`).
Duration ranges are two-element positive lists. Sampling is discrete uniform on
`minimum + k * duration_quantum`, including both endpoints; the interval must
contain a whole number of quantum steps. Large GPU choices are sampled uniformly
and independently of duration. Mixed/bursty build exactly `small_count` small jobs
and then shuffle the combined list.

The four supplied baseline files preserve the parameter sheet:

| Scenario | Jobs / GPUs | Duration in minutes | Arrival pattern in minutes |
|---|---|---|---|
| Small | 100 jobs; 1 GPU/job | Integer 2–10 | Exponential mean gap 0.94 |
| Large | 100 jobs; 4 or 8 GPUs, equally likely | Integer 60–180 | Exponential mean gap 112.5 |
| Mixed | Exactly 75 small / 25 large | Same class-specific ranges | Exponential mean gap 28.83 |
| Bursty | Same mixed jobs, order and attributes for the same seed | Same as mixed | Ten jobs every 288.3, starting at zero |

These files use 8 identical GPU slots. Generated durations are already wall times
at their requested GPU counts. The network sensitivity file adds nonzero
communication to those compute durations; it is deliberately a separate study.

`heterogeneous_training` samples continuous uniform `work: [min,max]` and uniformly
chooses one `throughput_profiles` mapping. Each mapping contains compatible GPU
types and positive progress/second values. Every job uses one GPU. These are
absolute per-type rates: training does not also multiply them by `node.speed`.
`communication_gb` and `collective_steps` are not accepted generator fields here;
profiled generated jobs have no collective communication.

Inference token ranges are inclusive integer ranges. Every generated request uses
the configured fixed KV-memory reservation and SLOs. Database duration sampling
uses its quantum; `weighted_memory` and `compute_fraction` are continuous uniform
ranges. Compute fractions are strictly positive and at most one. Memory is GB.

## Mode-specific model parameters

| Inference `model` key | Meaning | YAML-loader default |
|---|---|---|
| `prefill_tokens_per_second` | Reference prefill rate on one speed-1 GPU | 10,000 |
| `decode_tokens_per_second` | Aggregate reference output-token rate | 1,000 |
| `batch_overhead` | Occupied time before productive batch compute | 0.002 seconds |
| `max_batch_size` | Maximum requests in one phase batch | 8 |
| `prefill_active_fraction` | Productive arithmetic fraction during prefill compute | 0.9 |
| `decode_active_fraction` | Productive arithmetic fraction during decode compute | 0.5 |
| `model_memory_gb` | Resident model reservation on **every** serving GPU | 20 |
| `slack_threshold` | SLAI urgency margin, in input time units | 0.02 seconds |

Defaults stated in seconds retain their physical value even when input
`time_unit` is minutes. Supplied YAML may override defaults. Rates are positive;
overhead/slack/model memory may be zero. The model must leave request memory on
every serving GPU; each request must fit at least one replica.

Database accepts only `model.max_concurrent`, a positive integer defaulting to
`4`. This is the total concurrent-query limit **per GPU**, including already
running queries. There are no supported training `model` keys.

## Explicit job records

Replace the entire generated-workload mapping with `workload: {jobs: [...]}`.
IDs must be unique. Arrival defaults to zero. All unsupported fields are rejected.

| Mode | Required job fields beyond `id` | Optional fields |
|---|---|---|
| Training | `duration`; alternatively paired `work` and `throughput` | `arrival_time`, `gpus` (1), `active_fraction` (0.9), `memory_gb` (0), `communication_gb` (0), `collective_steps` (0), `attained_service` (0 GPU-seconds), `work`, `throughput` |
| Inference | `prompt_tokens`, `output_tokens` | `arrival_time`, `memory_gb` (1), `ttft_slo` (1 second), `tbt_slo` (0.05 second) |
| Database | `duration`, `weighted_memory` | `arrival_time`, `compute_fraction` (0.5), `active_fraction` (0.9) |

Training also accepts the source-sheet aliases `job_id`, `gpus_required`,
`arrival_time_minutes`, and `duration_minutes`. The two `_minutes` aliases always
mean minutes, independently of `time_unit`. Do not supply an alias and its canonical
field together. Throughput profiles require exactly one GPU and both `work` and
`throughput`; a missing reference `duration` is inferred, but execution uses the
profile on the assigned type.

Generated `workload.json` is an evidence snapshot, not a directly accepted job
input file. To reuse its records as `workload.jobs`, retain only the canonical
input fields above and remove generated metadata such as `job_class`. To rerun an
entire experiment unchanged, use its `resolved_config.yaml` instead.

Save this complete example as `configs/manual_backfill.yaml`:

```yaml
schema_version: 1
name: manual_backfill
mode: training
time_unit: seconds
seeds: [1]  # A fixed trace is one observation, not independent seed replicates.
cluster:
  nodes:
    - {id: node-0, gpus: 4, memory_gb: 40}
simulation:
  horizon: null
  target_utilization: 0.70
workload:
  jobs:
    # Durations are already wall times at the requested GPU count.
    - {id: A, arrival_time: 0, duration: 10, gpus: 2, active_fraction: 1}
    - {id: B, arrival_time: 1, duration: 4, gpus: 4, active_fraction: 1}
    - {id: C, arrival_time: 2, duration: 2, gpus: 2, active_fraction: 1}
schedulers:
  - {name: fifo}
  - {name: sjf}
  - {name: easy_backfill}
model: {}
```

```bash
python3 -m gpu_experiments run configs/manual_backfill.yaml --output results/manual_backfill
```

FIFO completes at 16 seconds; EASY admits C at time 2 without delaying B's start
at time 10 and completes at 14 seconds. Effective GPU work is 40 GPU-seconds in
both runs, so utilization/effective utilization are 62.5% and about 71.43%.

## YAML study files and output provenance

Study files have `schema_version: 1`, `name`, and a nonempty `experiments` list.
Each entry contains `name`, a `config` path relative to the study file, and optional
`overrides`. Overrides recursively merge mappings; lists and scalar values are
replaced. Overrides are applied **before** validation and unit conversion, so
their time values use the referenced config's `time_unit`.

```yaml
schema_version: 1
name: bandwidth_comparison
experiments:
  - name: fabric_50
    config: ../configs/training_network.yaml
    overrides: {cluster: {network: {inter_node_gbps: 50}}}
  - name: fabric_200
    config: ../configs/training_network.yaml
    overrides: {cluster: {network: {inter_node_gbps: 200}}}
```

Keep seeds identical across variants to preserve paired jobs. Capacity studies
in `studies/sensitivity.yaml` hold the job list and arrivals fixed while changing
the number of devices; they are not weak-scaling experiments. Cooling variants
change PUE without changing compute speed. The core study runs all eight concrete
scenario files.

Results retain the original `input.yaml` and a normalized, rerunnable
`resolved_config.yaml` with source paths pointing to copied snapshots. In a suite,
the resolved config includes overrides; the copied original input does not.
The proposal and research-notes source snapshots are text extracts from the
supplied PDFs; the Markdown requirements retain their source text. These
snapshots are copied as files and hashed, rather than reinterpreted at run time.
The input seed workload is saved before any scheduler runs. Per-policy manifests
record scheduler selectors, configuration/workload hashes and source hashes.
`summary.csv`, `aggregated.csv`, and `paired_differences.csv` support analysis;
the first configured policy is the paired-difference baseline. Optional plots
show sample standard deviation across seeds, not confidence intervals.
