# Shared implementation contract

All internal times and output durations are seconds. YAML supports seconds or
minutes and strict normalization. Top-level config keys: schema_version, name,
mode, seeds, time_unit, sources, cluster, simulation, workload, schedulers, model.

`config.load_config(path)` and `validate_config(raw)` return normalized config.
`config.load_yaml(path)` parses raw YAML with duplicate-key rejection.
`workloads.generate_workload(config, seed)` returns jobs. Engines expose
`simulate(config, jobs, scheduler)` and return metrics, jobs, timeline, plus
optional batches/tokens/decisions lists. Engines must not mutate their inputs.

Cluster nodes: id, type, gpus, memory_gb, speed, idle_watts, busy_watts.
Network: inter_node_gbps, intra_node_gbps, latency_us, contention.
Cooling: pue, compute_factor. Simulation: horizon (null drains), target_utilization.
Schedulers: mappings with name, label, placement, options. Training supports
fifo/sjf/easy_backfill/tiresias_las/gavel_greedy; placements pack/spread/gavel_greedy.
Inference supports fifo/rad/slai; database supports fifo/multiqx.

Training jobs: id, arrival_time, duration (wall compute duration AT requested GPU
count), gpus, active_fraction, memory_gb, communication_gb, collective_steps,
attained_service (GPU-seconds). Optional throughput type->work/second and work
require one-GPU jobs. Never divide duration by requested GPU count again.

Inference requests: id, arrival_time, prompt_tokens, output_tokens, memory_gb,
ttft_slo, tbt_slo. Model: prefill_tokens_per_second, decode_tokens_per_second,
batch_overhead, max_batch_size, prefill_active_fraction, decode_active_fraction,
model_memory_gb, slack_threshold. Each GPU is an independent replica. Prefill
precedes decode; the first decode completion emits the first output token.

Database queries: id, arrival_time, duration, weighted_memory, compute_fraction,
active_fraction. Each GPU has model.max_concurrent slots. Progress multiplier
min(1,1/sum(compute_fraction)) bounds shared GPU compute demand; include device
speed and cooling factor in progress but not normalized effective GPU counts.

common.py exposes gpu_devices(config), summarize(config,jobs,timeline,extra=None),
distribution(values,prefix), percentile(values,q). Devices contain id,node_id,type,
memory_gb,speed,idle_watts,busy_watts. Timeline rows have start,end,allocated_gpus,
effective_gpus,queue_length; optional memory_used_gb,network_wait_gpus,
other_overhead_gpus,power_watts. All GPU fields are counts. Intervals must cover
[0,horizon or makespan] with no gaps. Job rows have id,arrival_time,start_time,
finish_time,status (completed/running/waiting/not_arrived). Incomplete times are
null; completed-only latency samples and unfinished counts must be explicit.

Every policy in a seed receives the same job list by independent copy. No imports
from archived code. Tests use unittest. Source documents are snapshotted evidence;
YAML is the executable input.
