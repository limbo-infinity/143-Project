# Instructions and context for the next coding agent

## Objective and active code

Work in `actual experiments/`. The research question is when scheduling can
reach **70% effective GPU utilization** under controlled workload, placement,
capacity and network conditions, and what happens to latency and throughput.
These are synthetic modeling experiments, not production measurements. Do not
tune inputs solely to force the target or claim that a policy universally wins.

The completed simulator is installed in this Mac project. The old implementation
is preserved under `old code/`, and the partial rebuild is preserved in a
timestamped `actual experiments - previous ...` folder. Do not import either
archive into the active codebase. The user's request for a fresh codebase overrides the
older handoff's instruction not to replace the simulator. FIFO, SJF and EASY
remain available in the new implementation.

## Read before changing behavior

1. `actual experiments/sources/proposal_extracted.txt` — project research direction.
2. `actual experiments/sources/research_notes_extracted.txt` — workload/algorithm notes.
3. `actual experiments/sources/gpu_scheduling_parameters.md` — exact four training distributions.
4. `actual experiments/sources/TOMMASO_HANDOFF.md` — job categories and simplified policy contracts.
5. `actual experiments/docs/ALGORITHMS.md`, `MODEL_AND_METRICS.md`, and `CONFIGURATION.md`.

YAML is the executable input. Markdown and proposal excerpts are source evidence;
the simulator does not interpret arbitrary prose as configuration. Runs copy
referenced source documents and record hashes. Update source provenance, YAML,
documentation and relevant tests together when requirements change. Additional
cost models belong in separately named sensitivity cases, not silent changes
to the original fixed-duration training baselines.

## Run and verify

From the project root:

```bash
cd "actual experiments"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m gpu_experiments validate configs/training_mixed.yaml
python3 -m gpu_experiments run configs/training_mixed.yaml --output results/my_mixed --plot
python3 -m gpu_experiments run configs/inference_chat.yaml --output results/my_inference --plot
python3 -m gpu_experiments suite studies/core.yaml --output results/my_core --plot
python3 -m gpu_experiments suite studies/sensitivity.yaml --output results/my_sensitivity --plot
python3 -m unittest discover -s tests -v
```

Choose new or empty output folders. The CLI refuses to overwrite completed runs.
Python 3.10+ and PyYAML are required; matplotlib is optional unless using `--plot`.
No GPU/CUDA/database service is needed. Tests use unittest. Package installation
with `python3 -m pip install -e '.[plots]'` also provides `gpu-experiments`.

## Modules and extension points

- `config.py`: strict duplicate-safe YAML and normalization to seconds.
- `workloads.py`: seeded generation, fixed trace import, paired scenario identity.
- `training.py`: gang placement, runtime, network contention and training policies.
- `inference.py` / `inference_policies.py`: replicas, KV budgets, batches and token SLOs.
- `database.py`: memory admission and bounded shared compute.
- `common.py`: resource identities, interval integrals and common metrics.
- `runner.py`: experiment/suite execution, snapshots, CSV/JSON and plots.
- `__main__.py`: CLI. `tests/`: analytical/behavioral regressions.

To add a scheduler, register its supported category in config.py, implement its
decision logic, and add a YAML case and test where it makes a distinct decision.
Keep policy decisions separate from clock/progress/resource accounting. Reject
unsupported inputs explicitly. Never alias a new research name to an unrelated
heuristic. Preserve clear distinctions between paper algorithms and adaptations.

## Required invariants

- All internal/output time values are seconds. Input time_unit converts time
  fields, not explicit per-second throughput, Gbit/s, latency_us or attained_service
  (always GPU-seconds).
- Training duration is already wall time at the requested GPU count. Never divide
  it by GPU count again. A training gang starts and releases all GPUs together.
- Baseline training: exactly 100 jobs on eight identical GPU slots. Mixed contains
  exactly 75 small/25 large jobs. For the same seed, bursty preserves mixed job
  attributes/order and changes only arrivals to ten-job bursts every 288.3 minutes.
- Generate each seed once and give each policy an independent copy. Fixed traces
  have one seed. Do not count duplicated traces or individual jobs as independent
  experiment replicates. Report paired differences across actual independent seeds.
- Only arrived, eligible jobs reach decisions. Enforce GPU, per-device memory,
  concurrency and type constraints. Validate impossible future jobs too.
- Integrate resource counts over elapsed intervals; never average event samples.
  Maintain 0 <= effective_utilization <= utilization <= 1. Memory occupancy is
  separate. Initial idle time and fixed-window idle tails count.
- Complete jobs exactly at the cutoff, but never launch at the cutoff. Keep
  unfinished/not-arrived rows. Completed-only latency requires completion counts
  and sample sizes; do not hide backlog or deadline censoring.
- EASY protects the head reservation under dynamic contention. LAS remains
  nonpreemptive admission. Gavel is greedy one-GPU placement, not full fairness
  optimization. RAD/SLAI/MultiQx are documented handoff-inspired adaptations.
- Prefill precedes decode. The first decode completion emits the first output
  token; this differs from some paper TTFT conventions and must stay documented.
- PUE alone affects estimated energy, not speeds/utilization. compute_factor is a
  separate explicit performance sensitivity. Power is a GPU-only proxy plus PUE.

## Remaining research scope

Site A Citadel Reno and Site B China Mobile Hohhot now have a reproducible
controlled partition study. Run `python3 -m gpu_experiments.site_study
studies/datacenters.yaml --output results/datacenters_new` from the active folder.
Read `docs/DATACENTER_STUDY.md` and `docs/DATACENTER_RESULTS.md` before extending
it. The two uploaded site sources are in `sources/datacenter_topology.yaml` and
`sources/hardware_profile.yaml`. Main results use equal compute speed on 32 GPUs
per site to isolate memory/network effects. The FP16 peak-proxy network sensitivity
is a separate labeled assumption. The full inventories remain metadata, and
facility calibration still requires measured application profiles and job traces.

Two calibrated data-center case studies still require actual workload traces and
application profiles. These examples provide controlled architecture/capacity
experiments, not calibrated real-facility replicas. Preemption, elastic training,
measured inference models, database operator memory/swapping, packet-level
networks, and electricity-price-aware deferral are future features, not implicit
capabilities of this implementation.
