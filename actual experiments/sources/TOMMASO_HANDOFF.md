# GPU Scheduling Project — Integration Handoff for Tommaso

## Scope / ownership

- **Tommaso:** Existing FIFO, SJF, EASY backfilling, event loop, job lifecycle, GPU availability, clock, performance metrics, plotting.
- **Karen:** Research-inspired scheduling functions in `research_schedulers.py`.
- **Pearl:** Synthetic training/inference/database workloads and arrivals.
- **Tom:** GPU counts, types, and memory configurations.

**Do not replace the simulator or FIFO/SJF/backfilling.** Import the research policies as additional scheduler options. All functions operate on job dictionaries and return decisions; they do **not** advance time or mutate state.

## First: agree on common conventions

- Use `id` (not `job_id`) in input dictionaries, or add an adapter.
- Use a consistent time unit (suggest seconds) for arrivals, service, deadlines and execution costs.
- GPU counts are integers; memory units should be consistent (e.g., GB).
- A policy only sees jobs that have already arrived and are eligible for scheduling.
- Define whether running jobs can be preempted. Initial implementation: **no preemption**.
- The simulator should validate returned IDs, enforce capacity, mark jobs running, release resources at completion, and calculate metrics.
- The existing research policy APIs are **not identical**; use thin adapters rather than changing the core event loop for each.

## 1. Tiresias / LAS — deep learning training

```python
selected_ids = tiresias_las(waiting_jobs, available_gpus)
```

Required waiting-job fields: `id`, `arrival_time`, `gpus`, `attained_service` (GPU-seconds). Returns a list of job IDs to **start**. Sorts jobs by least service, then admits those fitting free GPUs. **Important:** without preemption or periodic reprioritization, this is only LAS-inspired admission, not full Tiresias. The simulator increments `attained_service += allocated_gpus * elapsed_seconds` for running jobs. If later adding preemption, scheduling must consider running jobs and return explicit preempt/run decisions.

**Integration prompt:**
> Add `tiresias_las` as a scheduler option for training workloads. Initialize `attained_service=0` on every job. Update it each simulated interval using allocated GPUs × elapsed time. At job-arrival or GPU-release events, call the policy with eligible waiting jobs and currently free GPU count, then start the returned jobs. Do not alter existing FIFO/SJF/backfilling behavior. Add a test where a job with less attained service is selected before one with more, when both fit.

## 2. Gavel-inspired greedy placement — heterogeneous training GPUs

```python
assignments = gavel_greedy(waiting_jobs, {"A100": 2, "V100": 3})
# [('jobA', 'A100'), ('jobB', 'V100')]
```

Required fields: `id`, `arrival_time`, `throughput` mapping GPU type -> progress/second **on one GPU**. Assumes **one GPU per job**. Returns `(job_id, gpu_type)` pairs. Picks highest predicted throughput among currently free GPU types for each job in arrival order. **Not Gavel's optimization/fairness or time-share allocation.** Simulator must map type to an actual free GPU, track job work remaining, and update progress using selected type's throughput.

**Integration prompt:**
> Add a heterogeneous GPU configuration with per-type available counts. Support a `throughput` dictionary on each training job. Add `gavel_greedy` as a placement policy; call it with waiting jobs and currently free counts by type. Assign each returned job to a real GPU of that type, then advance its work by throughput × elapsed time. Initially require one GPU per job; reject unsupported multi-GPU jobs explicitly. Add tests that GPU counts are not oversubscribed and faster compatible GPUs are preferred when available.

## 3. RAD-inspired batching — LLM inference

```python
phase, ids = rad_toy(prefill_jobs, decode_jobs, max_batch_size,
                     prefill_cost, decode_cost)
# ('prefill', ['reqA', 'reqB']) or ('decode', ['reqC'])
```

Required fields: `id` for all requests; prefill/decode queues are supplied separately. `prefill_cost(batch)` and `decode_cost(batch)` are simulator-provided functions returning predicted batch runtime in seconds. Returns a **single batch decision** `(phase, list_of_ids)`; `(None, [])` means idle. Evaluates prefix batches of sizes 1..max and maximizes **requests/second**, not necessarily tokens/second. This toy function does not enforce KV-cache capacity; simulator must prefilter infeasible candidates or extend the policy.

**Integration prompt:**
> Add an inference workload mode with prefill and decode request queues. Provide deterministic batch-time estimation callbacks, such as prefill time based on total prompt tokens and decode time based on batch size. At each inference scheduling boundary, call `rad_toy`, execute only its chosen batch for the modeled duration, then update request stages and generated tokens. Ensure prefill completes before a request enters decode. Add tests that the returned batch size is within the limit and throughput-based selection changes with cost functions.

## 4. SLAI-inspired deadline scheduling — LLM inference

```python
phase, ids = slai_toy(prefill_jobs, decode_jobs, now,
                      max_batch_size, slack_threshold=0.02)
```

Prefill fields: `id`, `prompt_tokens`. Decode fields: `id`, `next_token_deadline` (absolute simulated time). Returns one batch `(phase, IDs)` or `(None, [])`. Selects urgent decode requests when their deadline is within `slack_threshold`; otherwise short prefills first; otherwise earliest-deadline decodes. **Caveat:** urgency is checked against `now`, not projected batch completion time; the simulator should test deadline misses, and a more realistic policy should use estimated batch runtime and memory capacity.

**Integration prompt:**
> Use the same inference workload and execution model as RAD so results are comparable. Track an absolute `next_token_deadline` for each decoding request, derived from its time-between-token SLO. Call `slai_toy` at batch boundaries with the current simulated time. Update deadlines after each token is generated. Track TTFT, per-token deadline misses and request throughput. Add tests that urgent decodes outrank prefills and that, without urgent decodes, shorter prefills go first.

## 5. MultiQx-GPU-inspired admission — database queries

```python
ids = multiqx_admission(waiting_queries, free_memory=16,
                       max_concurrent=4)
```

Required fields: `id`, `arrival_time`, `weighted_memory` (same units as free_memory). Returns query IDs to **admit/start**. Iterates in arrival order, admits any query fitting remaining memory, and can enforce a maximum number of newly admitted queries. **Important:** if `max_concurrent` is a total concurrency limit, pass `max_concurrent - len(running_queries)` rather than the full limit. Compute `free_memory = total_memory - running_queries_memory`. This models memory admission only, not swapping or interference.

**Integration prompt:**
> Add database query jobs with `weighted_memory`, estimated runtime, and arrival time. Track currently running queries and their occupied memory. On arrival/completion, calculate free memory and remaining concurrency slots, call `multiqx_admission` on waiting queries, then start selected queries. Release memory on completion. Track query waiting time, completion time, concurrency and memory occupancy. Add tests that no admission exceeds memory capacity or total concurrency limits.

## Recommended integration sequence

1. Keep existing FIFO/SJF/backfilling unchanged and add `Tiresias` to the **training** scheduler selector.
2. Add `Gavel` only after GPU types and per-job throughput profiles are represented.
3. Add a separate **inference** simulation mode, sharing its request and execution model between RAD and SLAI.
4. Add a separate **database** mode for MultiQx-GPU admission.
5. Compare policies **within the same workload category**, not training job completion times against inference TTFT.

## Suggested shared metrics

- Training: mean job completion/turnaround time (`finish - arrival`), mean queue wait, GPU occupancy, makespan, throughput in completed jobs/time.
- Inference: mean/median TTFT, token throughput, time-between-token SLO violation fraction, GPU occupancy and memory usage.
- Database: mean query turnaround/wait, completed queries/time, concurrent query count, memory occupancy.

## Important modeling notes

- GPU **occupancy** (fraction of GPUs allocated) is not the same as actual **SM utilization**; report which you measure.
- SJF and backfilling need estimates; distinguish predicted runtime from actual runtime if modeling estimation errors.
- All five research implementations are *simplified policy demonstrations*, not faithful reproductions of full research systems.
- For RAD and SLAI, the inference simulator must model prefill, decode, and batch execution times; a generic training-job simulator is insufficient.
- For MultiQx-GPU, weighted memory is a proxy for device-memory pressure; this version does not simulate swaps.

## Minimal smoke-test snippets

```python
from research_schedulers import *

print(tiresias_las([
    {'id':'a','arrival_time':0,'gpus':1,'attained_service':8},
    {'id':'b','arrival_time':1,'gpus':1,'attained_service':0},
], 1))  # ['b']

print(gavel_greedy([
    {'id':'a','arrival_time':0,'throughput':{'A100':10,'V100':5}}
], {'A100':1,'V100':1}))  # [('a','A100')]

print(rad_toy([{'id':'p'}], [{'id':'d'}], 1,
              lambda batch: 2.0, lambda batch: 1.0))  # ('decode', ['d'])

print(slai_toy([{'id':'p','prompt_tokens':10}],
               [{'id':'d','next_token_deadline':1.0}],
               now=0.99, max_batch_size=1, slack_threshold=0.02))  # ('decode', ['d'])

print(multiqx_admission([
    {'id':'q1','arrival_time':0,'weighted_memory':6},
    {'id':'q2','arrival_time':1,'weighted_memory':6},
], free_memory=10))  # ['q1']
```

