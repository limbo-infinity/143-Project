# Execution models and interpretation of results

The proposal asks whether scheduling can reach 70% GPU utilization while balancing
job completion time. This implementation makes **70% effective utilization** its
principal target and also reports allocated utilization. The source parameter
sheet specifies allocation, not arithmetic activity, so effective utilization
requires explicit additional modeling assumptions.

All supplied workloads, device rates, memory reservations, power values and useful
activity fractions are synthetic. GPU type labels are identifiers for profile
lookup, not calibrated predictions for those devices. No output is measured SM
utilization, model FLOPs utilization, or a measurement from a production data center.

## Common utilization denominator

Let (N) be the configured number of GPU slots and (T) the observation duration.
For each constant-state interval (k), let its length be \(\Delta t_k\), its
allocated GPU count (A_k), and its modeled useful arithmetic-active count (E_k).

\[
U = \frac{\sum_k A_k\Delta t_k}{NT},\qquad
U_{\mathrm{effective}} = \frac{\sum_k E_k\Delta t_k}{NT}.
\]

The implementation integrates interval **durations**, not an unweighted average
of event samples. Every interval satisfies

\[
0\leq E_k\leq A_k\leq N,
\qquad A_k=E_k+W_k+O_k,
\]

where (W_k) is modeled network-wait GPU count and (O_k) is other nonproductive
allocated time. Thus, for a positive observation window,

\[
1=\text{idle fraction}+U_{\mathrm{effective}}
+\text{network-wait fraction}+\text{other-overhead fraction}.
\]

`allocation_effectiveness` is effective GPU-seconds divided by allocated
GPU-seconds. `occupancy_effective_gap` is (U-U_{\mathrm{effective}}). Empty
zero-duration runs return zero utilization; missing latency observations return
JSON `null`/blank CSV cells, never invented zero latency.

The denominator counts GPU slots equally. It does not weight slots by peak FLOPs
or normalize different hardware types into a common work unit. Job throughput
profiles affect completion times and placement, not the slot-time denominator.

## What allocation means in each workload

| Mode | Allocated GPU count | Effective count | Memory occupancy |
|---|---|---|---|
| Training | All GPUs reserved by running gangs, including communication time | Gang size × useful-compute fraction × modeled fraction of time computing | Per-job memory requirement on every allocated GPU |
| Inference | One per GPU executing a batch, including launch overhead | Zero during launch; configured phase-active fraction during batch compute | Model weights on every replica plus resident request KV reservations |
| Database | One per GPU with at least one running query | Shared-capacity-normalized sum of useful query compute demands | Sum of live queries' weighted memory reservations |

These definitions use a consistent GPU-time denominator but distinct workload
models. Compare schedulers **within the same mode and inputs**. Memory utilization
is not substituted for GPU utilization. Inference model weights may remain in
memory while its GPU is idle, and a database query can reserve a GPU while using
only a small fraction of its arithmetic capacity.

## Training and collective communication

Training uses nonpreemptive gang scheduling: all requested GPUs start together and
remain reserved until completion. The source-sheet `duration` is a wall compute
time at that requested GPU count; it is **not divided by GPU count again**.
For an unprofiled job on devices with slowest relative speed (s) and configured
compute factor (c), compute time is

\[
C=\frac{\text{duration}}{sc}.
\]

A one-GPU job with `work` and type-specific `throughput` instead uses

\[
C=\frac{\text{work}}{\text{throughput}[\text{assigned type}]\,c}.
\]

Throughput is already work/second on that type and is not multiplied by
`node.speed` again. All compared training policies use the same execution model.

For (g>1) GPUs, the ring-inspired communication costs are

\[
L=2(g-1)\,\text{collective steps}\,\frac{\text{latency}_{\mu s}}{10^6},
\qquad
B=2\frac{g-1}{g}\,\frac{8\,\text{communication GB}}{\text{bandwidth Gbit/s}}.
\]

`communication_gb` is the sum of collective input payloads across the entire job,
before applying the ring expansion factor. Single-GPU jobs have no collective
cost. Jobs within one node use intra-node bandwidth; cross-node gangs use
inter-node bandwidth. With contention enabled, (m) simultaneously running
cross-node jobs with nonzero transfer volume share one abstract bottleneck, so
each has total modeled time (D=C+L+mB). Without contention, or for intra-node
jobs, (D=C+L+B).

The engine advances a normalized job-progress fraction at rate (1/D), recomputing
rates when the running set changes. This is an averaged fluid model, without
overlap of compute and communication. It does not simulate discrete AllReduce
bursts, network topology, packets, TCP loss, or retransmission backoff. With job
`active_fraction` (a), its contribution is

\[
A=g,\qquad E=g\,a\frac{C}{D},\qquad
W=g\frac{D-C}{D},\qquad O=g(1-a)\frac{C}{D}.
\]

The active fraction discounts useful arithmetic time but does not independently
slow the job's configured execution duration. Setting every baseline job to 0.9
therefore makes effective utilization 90% of allocation when communication is
zero. Changing this assumption is a sensitivity test, not scheduler improvement.

SJF and EASY use the supplied runtime/work/network parameters as exact estimates.
There is no runtime-estimation error model. EASY checks the first waiting job's
projected start with and without a backfill candidate using the same dynamic
contention rules. It protects that one reservation, not every waiting job.
LAS increments attained service by reserved GPUs × elapsed wall time, including
network wait, but is admission-only. Fresh zero-service jobs reduce this LAS
variant to arrival-order first-fit; no checkpointing or preemption is implied.

## Request-level inference

Each GPU is an independent serving replica. A request is assigned at prefill
admission and remains on that GPU until completion. Model weights occupy
`model_memory_gb` on each GPU throughout the observation. Each admitted request
reserves fixed `memory_gb` KV capacity from prefill start through final decode.
This is a conservative memory budget, not token-by-token KV growth or swapping.

For batch size (b), relative GPU speed (s), compute factor (c), and model
reference rates (r_p,r_d), phase compute durations are

\[
C_p=\frac{\sum_{i\in\mathrm{batch}}\text{prompt tokens}_i}{r_p sc},
\qquad C_d=\frac{b}{r_d sc}.
\]

Every batch first incurs `batch_overhead` (h), giving duration (h+C_p) or
(h+C_d). Launch time reserves the GPU but contributes zero effective compute.
Compute contributes `prefill_active_fraction` or `decode_active_fraction` of one
GPU. Interval boundaries separate launch and compute, so a cutoff in the middle
of a batch retains exactly the elapsed resource time but emits no premature token.

Each decode completion emits **one output token per request in its batch**. The
first token is emitted after the first decode, following prefill. Some real
serving systems count a token emitted at prefill completion; this simulator uses
a different explicit convention shared by all policies. It should not be compared
numerically with published TTFT results without aligning that convention and
calibrating the cost model.

The RAD approximation maximizes request phase-steps per second over feasible
queue-prefix batches. One prefill and one decode each count as a phase-step; this
objective is not the reported output-token throughput. SLAI uses deadline-ordered
decode, shortest-prefill ordering and batch-duration lookahead. Memory feasibility
is enforced after policy-specific ordering. These are documented handoff-inspired
policies, not the full papers' tiling, mixed-batch, or adaptive-latency systems.

First-token deadline is arrival + `ttft_slo`. After an emitted token, the next
deadline is that token's time + `tbt_slo`. Deadlines therefore reset from actual
emissions rather than a permanently fixed ideal token schedule. Inference's
`queue_length` includes arrived requests waiting for their next phase batch,
including resident decode-ready requests. Common `queue_wait_seconds` measures
only arrival to initial prefill launch; it does not sum all later batch waiting.

## Database queries

A query reserves `weighted_memory` on one GPU for its entire execution. This fixed
budget represents memory pressure; there are no operator stages, CPU swapping,
transfer-cost eviction, or cross-GPU query execution. Admission respects both
per-device memory and `max_concurrent`, including existing queries.

If the live queries on a GPU have `compute_fraction` values (f_i), let

\[
D=\sum_i f_i,\qquad q=\min(1,1/D).
\]

Every query's remaining uncontended reference duration decreases at rate (qsc),
where (s) is device speed and (c) the compute factor. Rates change immediately
when another query starts or finishes. For useful fractions (a_i), that GPU's
effective count is (q\sum_i f_i a_i\leq1). If at least one query is live, its
allocated count is one. Low-demand queries can overlap without saturating the
GPU; excess demand slows all live queries instead of granting free concurrency.

`mean_execution_seconds` and its quantiles use finish minus start.
`mean_slowdown` and its quantiles use turnaround divided by isolated duration on
the assigned device, `duration / (speed * compute_factor)`. Concurrency metrics
include time-weighted mean and peak live query counts across the whole cluster.

## Windows, censoring and metrics

With `horizon: null`, the window is `[0, final completion]`. Initial idle time and
the final draining tail count. A positive horizon fixes `[0, horizon]`, including
idle time after work finishes. A completion exactly at the cutoff counts; no new
work launches at that cutoff. Unfinished work is retained, not silently dropped.

| Common output | Definition or interpretation |
|---|---|
| `utilization`, `effective_utilization` | GPU-time fractions above, in `[0,1]` rather than percentages |
| `allocated_gpu_seconds`, `effective_gpu_seconds`, `available_gpu_seconds` | Auditable integral numerators and denominator |
| `utilization_target_met`, `effective_utilization_target_met` | Comparison with configured target, without changing execution |
| `mean_queue_wait_seconds`, `p50_queue_wait_seconds`, `p95_queue_wait_seconds` | Start minus arrival for completed jobs/requests/queries only |
| `mean_turnaround_seconds`, `p50_turnaround_seconds`, `p95_turnaround_seconds` | Finish minus arrival for completed records only |
| `latency_sample_count` | Number of completed records entering common latency statistics |
| `throughput_per_second` | Completed records divided by the full observation duration |
| `total_jobs`, `arrived_jobs`, `completed_jobs` | All input records; arrivals observed; completions observed |
| `unfinished_jobs`, `waiting_jobs`, `running_jobs` | Arrived incomplete work; pre-start backlog; started incomplete work |
| `not_arrived_jobs` | Input arrivals strictly after the observation cutoff |
| `completion_fraction` | Completed / arrived; zero when none arrived |
| `mean_queue_length`, `peak_queue_length` | Duration-weighted mean and interval peak; mode-specific waiting definition above |
| `oldest_unfinished_age_seconds` | Maximum cutoff minus arrival among arrived incomplete work |
| `waiting_job_age_seconds_sum` | Sum of cutoff minus arrival for never-started arrived work |
| `memory_utilization` | Integral of reserved GB divided by total device GB × observation duration |
| `peak_memory_used_gb` | Peak aggregate reserved memory, separate from GPU activity |

Quantiles use linear interpolation of sorted observations. Completed-only latency
can look better when a scheduler leaves long jobs unfinished; report completion
fractions and backlog beside latency. Empty samples are missing, not zero. A peak
computed from timeline intervals reflects states occupied for positive duration,
not a zero-duration state transition at the cutoff.

### Inference SLO denominators

| Inference output | Exact sample/denominator |
|---|---|
| `mean_ttft_seconds`, `median_ttft_seconds`, `p95_ttft_seconds` | Requests with a first emitted token, including requests still generating later tokens |
| `ttft_observed_requests` | Number of observed first tokens |
| `ttft_slo_miss_fraction` | Late first tokens plus already-overdue missing first tokens, divided by observed first tokens plus overdue missing first tokens |
| `ttft_slo_resolved_requests` | That TTFT denominator; incomplete requests whose first-token deadline has not passed remain unresolved |
| `ttft_unresolved_requests` | Arrived requests with neither an emitted first token nor an already-expired first-token deadline |
| `output_tokens_generated`, `output_token_throughput_per_second` | All emitted output tokens, including partial requests; throughput divides by the full duration |
| `mean_inter_token_seconds`, `p95_inter_token_seconds` | Observed differences between successive output-token times; excludes first-token delay |
| `inter_token_slo_miss_fraction` | Late observed inter-token intervals / observed inter-token intervals |
| `overdue_pending_inter_token_intervals` | Started requests with emitted tokens whose next token is overdue but unobserved at cutoff; report alongside observed-only TBT fractions |
| `token_deadline_miss_fraction` | Late emitted tokens / all emitted tokens, including first-token deadlines; pending missing tokens are excluded |
| `request_slo_miss_fraction` | Requests with any known observed/pending deadline failure / (known failed requests + completed requests without failures) |
| `request_slo_resolved_requests` | Denominator above; unfinished requests with no known failure are not assumed successful |
| `batches_started`, `batches_completed`, `mean_batch_size` | Counts and mean over started batches; incomplete batches remain in batch evidence |
| `peak_device_memory_gb` | Maximum reservation on an individual GPU |

Deadline comparisons use the inference engine's 1e-10-second numerical tolerance;
event times and cutoff completion accounting do not use that tolerance to finish
work early.

## Energy and experimental comparison

Each device contributes its configured `busy_watts` when allocated and
`idle_watts` otherwise. `gpu_energy_kwh` integrates that power over time and divides
by 3,600,000. `energy_kwh` multiplies GPU energy by PUE; energy per completion uses
that PUE-scaled quantity. Busy power applies during communication, launch and
low-use compute as well as useful arithmetic. These are coarse GPU-power proxies;
CPU, host memory, switches, storage and cooling dynamics are not explicitly
modeled. PUE-only changes cannot change latency or utilization.

The runner generates one workload per seed and clones it for every policy. It
also saves the workload and its hash. `aggregated.csv` reports descriptive means,
sample standard deviations, minima and maxima across independent seeds;
single-seed sample SD is blank. `paired_differences.csv` is policy minus the first
configured baseline on the same seed. Five seeds are an initial experiment, not
a proof of superiority. Do not treat individual jobs or repeated fixed traces as
independent workload replicates.

## Source-to-model boundaries

| Source | Used for | Additional assumptions or remaining work |
|---|---|---|
| `sources/proposal_extracted.txt` | 70% goal; scheduling, workload, capacity, network and cooling studies | Two real data-center case studies still need measured traces/profiles; no synthetic result establishes a real facility's utilization |
| `sources/gpu_scheduling_parameters.md` | Four exact training distributions, eight GPUs, same-dataset comparisons | Useful active fractions, power and memory were not specified; YAML exposes these assumptions |
| `sources/TOMMASO_HANDOFF.md` | Workload categories and simplified policy contracts | Simulator owns lifecycle/accounting; SLAI adds local duration lookahead and database adds bounded compute sharing |
| `sources/research_notes_extracted.txt` | Policy/scenario choices and networking motivation | No packet loss, full-paper scheduler reproduction, CPU/GPU task graph, dynamic thermal model, or electricity-price deferral is claimed |

See [ALGORITHMS.md](ALGORITHMS.md) for primary paper links and exact policy scope.
