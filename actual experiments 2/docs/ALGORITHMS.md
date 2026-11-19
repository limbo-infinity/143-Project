# Scheduling policies and research scope

This experiment suite studies the proposal's question: when can scheduling reach
70% GPU utilization, and what does that cost in waiting time, turnaround, and
service quality? Policy names in YAML select executable decision rules. They are
not descriptive labels applied after running a common FIFO algorithm.

The project inputs are [the proposal](../sources/proposal_extracted.txt),
[research notes](../sources/research_notes_extracted.txt),
[TOMMASO_HANDOFF.md](../sources/TOMMASO_HANDOFF.md), and
[gpu_scheduling_parameters.md](../sources/gpu_scheduling_parameters.md).
The user requested a fresh implementation; the earlier simulator is preserved in
`../../old code/`. The handoff's algorithm contracts and initial no-preemption
assumption guide this implementation. The new modules do not import the archive.

## YAML names and implemented decisions

Scheduler identifiers are scoped by `mode`. For example, training FIFO orders
whole jobs, while inference FIFO orders requests inside a prefill/decode model.
These are distinct decision problems, with common GPU-time accounting.

| Mode | YAML scheduler `name` | Decision and intended comparison |
| --- | --- | --- |
| `training` | `fifo` | Start jobs in arrival order. A blocked first waiting job prevents later jobs from starting. Baseline for head-of-line blocking. |
| `training` | `sjf` | Among jobs that fit now, choose the shortest predicted execution duration. Nonpreemptive; job durations are known exactly in these synthetic experiments. |
| `training` | `easy_backfill` | Protect the first waiting job's projected start and admit fitting later jobs only when they do not delay that reservation, including changes in network contention. Protects one waiting job, not all jobs. |
| `training` | `tiresias_las` | Among feasible waiting jobs, prefer least attained GPU-seconds, then arrival order. The handoff version only admits jobs and does not preempt running jobs. |
| `training` | `gavel_greedy` | Consider single-GPU profiled jobs in arrival order, skip those without a currently available compatible device, and assign each fitting job to its highest-throughput available type. Type decisions are mapped to real free devices. |
| `inference` | `fifo` | Select the phase containing the oldest arrived ready request; batch a same-phase arrival-order prefix. Ties favor decode. |
| `inference` | `rad` | Handoff RAD-inspired batch selection: enumerate feasible queue-prefix batches up to `max_batch_size`, then maximize selected request steps divided by modeled batch runtime. |
| `inference` | `slai` | Earliest-deadline decode versus shortest-prompt prefill, with batch-cost lookahead: prioritize decode when its predicted finish approaches a deadline or when running prefill first would overrun it. |
| `database` | `fifo` | Arrival-order query admission, stopping at a blocked head query under the same memory and concurrency limits as MultiQx. |
| `database` | `multiqx` | Scan arrived queries in arrival order, admitting those that fit remaining weighted memory and remaining concurrency slots, including fitting queries after a blocked one. |

Training also has a placement choice. `pack` favors consolidation; `spread`
distributes the allocation; `gavel_greedy` chooses a type using each job's
throughput profile and requires one GPU per job. Queue selection and placement
must be stated separately when comparing runs. A profile is also used to execute
the job under baseline placement, so switching policies does not change the job's
work model.

Selecting `name: gavel_greedy` forces that placement and uses arrival-order
first-fit admission. In contrast, `name: fifo` with `placement: gavel_greedy`
retains strict FIFO head blocking while changing only type assignment. Use the
latter when isolating placement from admission order. `pack` chooses the node
with the most available eligible devices first; `spread` cycles over nodes.

The shortened names `rad`, `slai`, and `multiqx` correspond to the handoff's
`rad_toy`, `slai_toy`, and `multiqx_admission` mechanisms. They do not certify
equivalence with the complete published systems. YAML can supply descriptive
`label` values for reports without changing the selected algorithm.

Inference uses independent GPU replicas with no request migration. Prefill
candidates are filtered for cumulative memory feasibility in the selected
policy's own order: arrival order for FIFO/RAD, shortest-prompt order for SLAI.
This prevents an arrival-order prefilter from silently overriding SLAI. RAD
ties favor decode. The pure `slai_toy` compatibility function retains the
handoff's current-time slack test; the engine supplies cost callbacks for the
lookahead extension. Fixed KV budgets persist from prefill admission to request
completion, including periods when another batch is executing.

## Relationship to the published systems

### Tiresias

Gu et al., **Tiresias: A GPU Cluster Manager for Distributed Deep Learning**,
NSDI 2019, especially Sections 3.2–3.3:
[paper](https://www.usenix.org/system/files/nsdi19-gu.pdf).

The paper uses attained GPU service in a discretized priority framework with
preemption, starvation promotion, and profiling-based placement. This suite
implements the handoff's narrower nonpreemptive LAS admission rule. Consequently,
fresh jobs with zero prior service reduce to arrival-order first-fit; their
results cannot demonstrate the full benefit of preemptive Tiresias. Prior
attained service can test the ordering contract, but does not create a
checkpoint/resume system. Do not claim Tiresias paper reproduction from these
runs.

### Gavel

Narayanan et al., **Heterogeneity-Aware Cluster Scheduling Policies for Deep
Learning Workloads**, OSDI 2020, Sections 3–5:
[paper](https://cs.stanford.edu/~matei/papers/2020/osdi_gavel.pdf),
[conference record](https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak).

Gavel formulates policy objectives using effective throughput and realizes
heterogeneous fractional allocations through scheduling rounds. The handoff
extracts only job-specific throughput-aware greedy placement. This suite does
not solve Gavel's allocation optimization or implement its time sharing,
migration, fairness, or multi-GPU allocation mechanism. Greedy choice can consume
a scarce fast device that would benefit a later job more; the implementation
does not promise globally optimal placement.

### RAD and SLAI

Bari, Hegde, and de Veciana, **Optimal Scheduling Algorithms for LLM Inference:
Theory and Practice**, 2025:
[arXiv record](https://arxiv.org/abs/2508.01002),
[author-hosted paper](https://users.ece.utexas.edu/~gustavo/papers/BHD25j.pdf).

RAD's Algorithm 1 operates in cycles, uses GPU tile dimensions to size decode
batches and prefill chunks, and bounds active requests. The handoff's greedy
prefix-batch score is a simpler proxy; RAD's throughput-optimality theorem does
not transfer to it.

SLAI (Section 6) uses measured batch times to identify critical decodes, then
builds token-budgeted batches containing critical decodes, prefills, and
noncritical decodes. This suite extends the handoff's fixed-slack test with
predicted batch-duration lookahead, but still executes one phase per batch. It
omits mixed batches, adaptive offsets, and kernel tiling. Deadline misses must
be measured rather than assumed absent.

The paper describes first-token generation at prefill completion. This suite's
explicit convention emits the first output token after the first decode batch,
and measures TTFT from arrival to that emission. This difference must be retained
when interpreting timings; synthetic TTFT values are not a replication of the
paper's experiment.

### MultiQx-GPU

Wang et al., **Concurrent Analytical Query Processing with GPUs**, PVLDB 7(11),
2014, especially Section 5:
[paper](https://www.vldb.org/pvldb/vol7/p1011-wang.pdf).

MultiQx-GPU combines query scheduling with device-memory swapping. Its weighted
memory demand is an execution-time-weighted average across query operators and
can change during execution. The handoff reduces this to a fixed admission
estimate. Here that value reserves a fixed GB-equivalent amount until completion;
there is no operator sequence, swapping, or eviction policy. A bounded synthetic
compute-sharing model prevents arbitrary concurrent work from producing
unbounded GPU utilization; this is a simulator extension, not a reproduction of
MultiQx's query engine.

## Why these scenarios use these policies

| Scenario | Policies to compare | What the experiment isolates |
| --- | --- | --- |
| Small, large, mixed, bursty training | FIFO, SJF, EASY backfill; LAS as an explicitly scoped additional baseline | Head-of-line blocking, job-size variation, gang-allocation gaps, and arrival bursts. Use the parameters document's same 100-job dataset for all policies. |
| Heterogeneous training | FIFO with ordinary placement versus `gavel_greedy` | Whether application-specific throughput profiles improve device assignment. Use identical profiled jobs and capacity in both runs. |
| Communication-heavy distributed training | FIFO/SJF/EASY with matched seeds, placement and bandwidth variations | Whether a busy allocation is actually productive, and how placement or fabric delay changes completion time. |
| Interactive LLM serving | FIFO, RAD-inspired, SLAI-inspired | Batch efficiency versus TTFT and inter-token latency, using identical prompts, output lengths, SLOs, and KV budgets. |
| Concurrent GPU analytics | FIFO versus MultiQx-inspired admission | Memory head-of-line blocking and the benefit/cost of query overlap under bounded compute capacity. |

The selection is a project design decision motivated by each mechanism. It is
not a claim that a named policy universally wins its scenario.

## Interpretation rules for future coding agents

- **Durations:** the parameters document gives wall time at the requested GPU
  count. Do not divide those durations by GPU count again. A throughput-profile
  job instead advances work using the selected device's supplied rate.
- **No future knowledge in admission:** only arrived, eligible work enters a
  live decision. Exact cost knowledge for SJF/backfill is a separate, declared
  oracle assumption.
- **Resources:** memory is per device; never pool capacity across independent
  replicas. Pass remaining concurrency slots after accounting for running work.
- **Comparable runs:** all policies in one scenario receive the same realized
  workload, horizon, hardware, and runtime model. Changing batch decisions may
  change execution costs through that shared model.
- **Utilization:** allocation/busy GPU-time, arithmetic-active GPU-time, and
  memory occupancy are distinct quantities. Common output names do not make
  inference tokens comparable with training jobs or database queries.
- **Censoring:** completed-only latency averages must be reported alongside
  arrived, completed, and unfinished counts. A finite workload draining faster
  also shortens its utilization denominator.
- **Claims:** synthetic speed, active fractions, power and bandwidth inputs are
  assumptions until calibrated. Passing simulator tests establishes consistency
  with this model; it does not validate paper performance or real data centers.
- **Extensions:** implement and test preemption/checkpoint cost, RAD tiling,
  SLAI mixed batches, or MultiQx dynamic memory as explicitly versioned changes
  before describing them as implemented.

Primary references were checked on 2026-11-12 UTC. Source PDFs define the full
systems; the local handoff and executable code define this project's narrower
contracts.
