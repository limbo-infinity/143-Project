# Site A Reno and Site B Hohhot study

The study reads `sources/datacenter_topology.yaml` and
`sources/hardware_profile.yaml`, supplied with the project, through
`gpu_experiments/site_study.py`. Run it from `actual experiments/`:

```bash
python3 -m gpu_experiments.site_study studies/datacenters.yaml --output results/datacenters_new
```

All study inputs are in `studies/datacenters.yaml`. Each generated case also has
a standard simulator YAML under the output's `inputs/` directory. Standard runs
snapshot the two source YAMLs and the study, plus exact jobs and scheduler inputs.

## Scope and hardware mapping

| Quantity | Site A, Citadel Campus Reno | Site B, China Mobile Hohhot |
|---|---:|---:|
| Source node inventory | 128 | 2,500 |
| GPUs/node | 8 | 8 |
| Source GPU inventory | 1,024 | 20,000 |
| Simulated partition | 4 nodes, 32 GPUs | 4 nodes, 32 GPUs |
| Supplied GPU profile | B200 | Ascend 910B |
| Memory/GPU | 192 GB | 64 GB |
| Intra-node bandwidth | 1,800 Gbps | 392 Gbps |
| Inter-node bandwidth | 800 Gbps | 200 Gbps |
| Communication latency | 0.8 microseconds | 2.4 microseconds |

These are assumed facility configurations from the supplied YAML. Results apply
to these controlled 32-GPU partitions with synthetic workloads. Full-facility
utilization requires actual arrival traces and calibration. Scaling GPU count
without scaling demand would answer a different capacity question.

The source topology names and uptime tiers are retained in source snapshots.
The runtime maps topology to intra/inter-node bandwidth, collective latency and
one shared abstract inter-node bottleneck. Detailed switch routing, RDMA behavior,
rack cooling constraints, temperature-dependent throttling and facility power-cap
enforcement have no dynamic model. No thermal speed penalty is inferred solely
from the cooling label. The requested subset has its own GPU-time denominator.

## Compute assumptions

`equal_compute` sets every GPU speed to one, so the main comparison isolates the
supplied memory and network differences while holding compute execution equal.
Baseline training without communication should therefore reproduce identical
performance across sites. This is a control case.

`fp16_peak_proxy` adds a network-workload sensitivity with B200 speed
`5.0 / 0.376 = 13.297872...`, relative to the Ascend profile's FP16 peak. It
uses identical jobs and arrivals. This multiplier is a hypothetical application
speed assumption derived from supplied peak specifications. Application timing,
precision, software stack and attainable throughput require calibration before
using the multiplier as a real workload prediction. A faster GPU can reduce
allocation utilization under fixed arrival demand while reducing turnaround.

The inference and database main comparisons hold compute rates equal. The device
memory capacity affects batch feasibility and query concurrency. Raw HBM bandwidth
is retained in the hardware snapshot. Its application-specific effect is folded
into the configured service rates and active fractions, which are held constant
in this controlled study. Peak FP4/FP8 values are unused because these runs do not
declare FP4/FP8 workloads.

## Workloads and scheduling

- Small training has 100 one-GPU jobs lasting 2–10 minutes. The arrival gap is
  0.235 minutes, scaled from the original 8-GPU source case to 32 GPU slots.
- Large training has 100 jobs using 16 or 32 GPUs for 60–180 minutes. These
  half/full-partition gangs exercise multi-node allocation.
- Mixed training has exactly 75 small jobs and 25 large jobs. Its 28.30078125-minute
  mean gap targets approximately 80% expected compute demand before communication.
- Bursty training preserves mixed job attributes and order for the same seed.
  Ten jobs arrive every 283.0078125 minutes.
- Network training adds the explicitly synthetic 30,000 GB collective input and
  10,000 collective steps/job to the bursty workload. Single-GPU jobs have no
  collective communication. Communication extends the base compute duration.
- Inference uses 240 requests, a common 48 GB resident model and 4 GB KV budget per
  request. The Hohhot profile leaves 16 GB for four resident requests/GPU, while
  Reno leaves 144 GB. The batch size limit is eight. Memory and phase ordering
  interact with the FIFO, RAD-inspired and SLAI-inspired policies.
- Database uses 240 queries with 16–48 GB weighted memory, 2–10 second isolated
  runtimes and up to four concurrent queries/GPU. FIFO and MultiQx-inspired
  admission share the same bounded compute model.

Training compares FIFO, SJF, EASY backfill and nonpreemptive LAS admission. The
network study also compares EASY spread placement. There is one GPU type within
each site partition, so Gavel's heterogeneous placement decision has no additional
type choice in these cases.

All policies and both sites reuse identical job attributes and arrivals per seed.
Every case has five independent seeds. Cross-site workload identity is checked
when generating the final report. Each drain run must complete all jobs and
satisfy `0 <= effective_utilization <= utilization <= 1`.

## Power and result interpretation

GPU busy power uses the hardware profile's maximum TDP. Idle power is assumed
50 W/GPU, PUE is assumed 1.2 at both sites, and compute_factor is one. Energy
therefore estimates modeled GPU power multiplied by a common PUE. Source facility
MW ratings are recorded as metadata. They do not establish actual power draw or
the PUE of either site. Memory pressure and scheduling gains should be interpreted
alongside throughput, turnaround, TTFT, SLO misses and modeled energy.

The output root contains `RESULTS.md`, `site_comparison.csv`, `site_comparison.png`,
`site_mapping.json` and all per-case raw evidence under `runs/`. CSV times are
seconds. Per-case `summary.csv` and `aggregated.csv` retain the standard simulator
metrics. The report uses the executed study’s seed counts, site inventories,
partition sizes, utilization target, and power assumptions. The chart shows the
executed equal-compute scenarios when available and the FP16 peak-proxy scenario
when that is the only speed model. Its reference line marks the configured target.
