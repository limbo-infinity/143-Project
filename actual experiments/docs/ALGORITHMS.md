# Scheduling policies and research scope

The proposal asks when scheduling can reach 70% GPU utilization, and what that
costs in waiting time, turnaround, and service quality. YAML policy identifiers
select executable decision rules, not labels added after a common FIFO run.

Project inputs: [proposal](../sources/proposal_extracted.txt),
[research notes](../sources/research_notes_extracted.txt),
[TOMMASO_HANDOFF.md](../sources/TOMMASO_HANDOFF.md), and
[gpu_scheduling_parameters.md](../sources/gpu_scheduling_parameters.md).
The new modules are self-contained and do not import the earlier toy codebase.
The handoff's algorithm contracts and initial no-preemption assumption guide
the research-inspired implementations.

## YAML names and executable mechanisms

Names are scoped by `mode`: training FIFO orders jobs, inference FIFO chooses
request batches, and database FIFO controls query admission.

| Mode | YAML scheduler `name` | Implemented decision |
| --- | --- | --- |
| `training` | `fifo` | Arrival-order jobs; a blocked head prevents later jobs from starting. |
| `training` | `sjf` | Shortest predicted runtime among jobs that fit now; no preemption. Exact synthetic runtimes are an oracle assumption. |
| `training` | `easy_backfill` | Protect the first waiting job's projected start. Admit fitting later work only if the reservation is not delayed, including changes in network contention. |
| `training` | `tiresias_las` | Prefer feasible waiting jobs with least attained GPU-seconds, then arrival order. Admission only; running jobs are not preempted. |
| `training` | `gavel_greedy` | Scan jobs in arrival order, skipping those without an available compatible GPU, and assign fitting single-GPU jobs to their highest-throughput available type. |
| `inference` | `fifo` | Select the phase containing the oldest arrived feasible ready request, then an arrival-order batch for that phase; ties favor decode. |
| `inference` | `rad` | Enumerate memory-feasible prefill/decode prefixes up to the batch limit; maximize selected request steps divided by batch runtime; ties favor decode. |
| `inference` | `slai` | Earliest-deadline decode versus shortest-prompt prefill, with cost lookahead. Decode is prioritized when its predicted finish approaches a deadline or running prefill first would overrun it. |
| `database` | `fifo` | Strict arrival-order query admission; stop at an unplaceable head query. |
| `database` | `multiqx` | Scan queries in arrival order and admit those fitting remaining memory and concurrency slots, including queries after an unplaceable head. |

Training's `placement` is a separate decision. `pack` chooses the node with the
most available eligible GPUs first; `spread` cycles over nodes;
`gavel_greedy` uses job-specific throughput profiles and requires one GPU per
job. All policies execute profiled jobs with the same supplied throughput model.
Selecting `name: gavel_greedy` forces Gavel placement and uses arrival-order
first-fit admission. `name: fifo` with `placement: gavel_greedy` retains strict
head blocking while changing only assignment. Use the latter to isolate placement.

EASY protects one waiting job, not all reservations. Its comparison is
conservative at floating-point boundaries: a slightly later computed projection
can reject an otherwise safe candidate. This is preferable to allowing a real
reservation delay through a relative tolerance.

Inference uses independent GPU replicas, with no request migration. Prefill
memory filtering occurs in each policy's own order: arrival order for FIFO/RAD,
shortest prompt for SLAI. Feasible candidates can skip requests that do not fit
remaining per-device KV memory; this FIFO baseline therefore does not impose
global memory head blocking across all replicas. Model memory persists, and
request KV budgets persist from prefill admission through completion.

The shortened `rad`, `slai`, and `multiqx` identifiers correspond to the
handoff's `rad_toy`, `slai_toy`, and `multiqx_admission`. The pure `slai_toy`
compatibility function retains the handoff's current-time slack test; the engine
supplies cost callbacks for the lookahead extension. Descriptive YAML `label`
values change report labels, not the selected algorithm.

## Published systems versus this implementation

### Tiresias

Gu et al., **Tiresias: A GPU Cluster Manager for Distributed Deep Learning**,
NSDI 2019, Sections 3.2–3.3:
[primary paper](https://www.usenix.org/system/files/nsdi19-gu.pdf).

Tiresias uses attained GPU service in a discretized priority framework with
preemption, starvation promotion, and profiling-based placement. This suite
implements the handoff's narrower nonpreemptive LAS admission. Fresh jobs with
zero prior service become arrival-order first-fit; these runs cannot demonstrate
the full benefits of preemptive Tiresias. Prior attained service tests ordering
without implementing checkpoints or resume.

### Gavel

Narayanan et al., **Heterogeneity-Aware Cluster Scheduling Policies for Deep
Learning Workloads**, OSDI 2020:
[primary paper](https://cs.stanford.edu/~matei/papers/2020/osdi_gavel.pdf),
[conference record](https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak).

Gavel formulates policy objectives through effective throughput and implements
heterogeneous fractional allocations through scheduling rounds. The handoff
extracts only throughput-aware greedy placement. This suite omits allocation
optimization, time sharing, migration, fairness, and multi-GPU Gavel allocation.
Greedy assignment need not be globally optimal: an early job can occupy a device
that would benefit a later job more.

### RAD and SLAI

Bari, Hegde, and de Veciana, **Optimal Scheduling Algorithms for LLM Inference:
Theory and Practice**, 2025:
[arXiv record](https://arxiv.org/abs/2508.01002),
[author-hosted paper](https://users.ece.utexas.edu/~gustavo/papers/BHD25j.pdf).

RAD's Algorithm 1 uses cycles, tile-sized decode groups, tiled/chunked prefills,
and bounds on active requests. The handoff's greedy prefix score is a simpler
proxy; the paper's throughput-optimality theorem does not transfer to it.

SLAI Section 6 uses measured batch times to identify critical decodes and builds
token-budgeted batches with critical decodes, prefills, and noncritical decodes.
This suite adds predicted-duration lookahead to the handoff's fixed-slack test,
but executes one phase per batch. Mixed batches, adaptive offsets, and kernel
tiling remain omitted; deadline misses must be measured.

The paper describes first-token emission at prefill completion. This suite emits
its first output token after the first decode batch and measures TTFT to that
emission. Its timings therefore do not reproduce the paper's experiment.

### MultiQx-GPU

Wang et al., **Concurrent Analytical Query Processing with GPUs**, PVLDB 7(11),
2014, especially Section 5:
[primary paper](https://www.vldb.org/pvldb/vol7/p1011-wang.pdf).

MultiQx-GPU combines scheduling with device-memory swapping. Weighted memory
demand is an execution-time-weighted average over query operators and can vary
during execution. The handoff reduces it to a fixed admission estimate; this
suite reserves that GB-equivalent amount until completion. Operator sequences,
swapping, and eviction are omitted. Bounded synthetic compute sharing prevents
arbitrary concurrency from producing unbounded useful GPU work. This sharing
model is a simulator extension, not a reproduction of MultiQx's query engine.

## Policy choices for each scenario

| Scenario | Comparison | Research question |
| --- | --- | --- |
| Small/large/mixed/bursty training | FIFO, SJF, EASY; LAS as a scoped additional baseline | How do size variation, gang requests, head blocking, and bursts change utilization and delay? |
| Heterogeneous training | Ordinary FIFO placement versus Gavel greedy | Do job-specific throughput profiles improve assignment on a fixed heterogeneous cluster? |
| Communication-heavy training | Matched policies/seeds with placement and bandwidth variations | When do communication stalls separate GPU occupancy from useful work? |
| Interactive LLM serving | FIFO, RAD-inspired, SLAI-inspired | What is the tradeoff between batching efficiency, TTFT, and inter-token SLOs? |
| Concurrent GPU analytics | FIFO versus MultiQx-inspired | Can memory-aware overlap reduce head blocking without violating capacity or overclaiming useful compute? |

These choices are project design decisions motivated by the mechanisms. They
are not claims that a named algorithm universally wins its workload category.

## Rules for future coding agents

- Training durations in the parameters document are already wall time at the
  requested GPU count. Never divide them by GPU count again.
- Only arrived, eligible work enters decisions. SJF/backfill's exact cost
  knowledge is a separately declared assumption.
- Memory is per device. Pass remaining concurrency slots after accounting for
  running work; never pool replica memory.
- Reuse identical realized jobs, hardware, horizon, and runtime models across
  compared policies. Differences must come from scheduling decisions.
- Keep allocation/busy GPU time, arithmetic-active GPU time, and memory
  occupancy distinct. Common metrics do not make tokens, jobs and queries
  interchangeable units of throughput.
- Report unfinished counts beside completed-only latency distributions. For
  draining workloads, finishing sooner also shortens the utilization denominator.
- Synthetic speed, activity, power, and network inputs require calibration
  before drawing conclusions about real facilities.
- Add explicitly versioned implementations and tests before claiming
  preemptive Tiresias, full Gavel, RAD tiling, SLAI mixed batches, or dynamic
  MultiQx memory management.

Primary references were checked on 2026-11-12 UTC. The papers define the full
systems; the local handoff and executable modules define this suite's narrower
contracts.
