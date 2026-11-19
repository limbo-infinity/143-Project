# Internal module contract

All internal time values are seconds. Input YAML `time_unit` is seconds or minutes; the loader converts time-based values. Engines receive a normalized plain dictionary config and an independent list of plain dictionary jobs. No engine imports the archive.

Top-level: schema_version=1, name, mode (training/inference/database), seeds, time_unit, cluster, simulation, workload, schedulers, model.
Cluster: nodes list of {id, type, gpus, memory_gb, speed, idle_watts, busy_watts}; network {inter_node_gbps, intra_node_gbps, latency_us}; cooling {pue, compute_factor}.
Simulation: horizon (seconds or None), target_utilization.
Schedulers: list of {name, label, placement, options}; labels unique. Training names fifo/sjf/easy_backfill/tiresias_las/gavel_greedy; placement pack/spread/gavel_greedy. Inference names rad/slai/fifo. Database names fifo/multiqx.

`config.load_config(path)` -> normalized config. `workloads.generate_workload(config, seed)` -> list of jobs. Workload `jobs` may give explicit records instead of a generator. Generator names small/large/mixed/bursty/heterogeneous_training/inference/database. All fields documented by generator module. Source references are optional config `sources` strings and must be snapshotted by runner.

Training jobs: id, arrival_time, duration (exclusive-GPU compute-phase wall seconds at requested GPU count on speed=1), gpus, active_fraction, memory_gb, communication_gb, collective_steps, attained_service (GPU-seconds). Optional throughput mapping GPU type -> work/second, work scalar; profile jobs require 1 GPU. Duration is NOT divided by GPU count again. Model adds communication separately if nonzero.
Inference requests: id, arrival_time, prompt_tokens, output_tokens (>=1), memory_gb (per request KV budget), ttft_slo, tbt_slo. Cluster GPU slots act as independent replicas with per-device memory. `model` keys prefill_tokens_per_second, decode_tokens_per_second, batch_overhead, max_batch_size, prefill_active_fraction, decode_active_fraction, model_memory_gb, slack_threshold. Prefill completes before first decode output token. TTFT measured on first emitted output token. Models and KV reservations occupy memory but only running batches count allocated GPU busy time.
Database queries: id, arrival_time, duration (wall time at uncontended compute demand), weighted_memory (GB), compute_fraction (0<f<=1), active_fraction (0..1). Each GPU independently admits concurrent queries; rate multiplier min(1,1/sum(compute_fraction)) bounds shared compute. Effective fraction on each GPU=sum(compute_fraction*active_fraction)*rate_multiplier, allocated fraction=1 if any live query. `model.max_concurrent` per GPU.

Each engine `simulate(config, jobs, scheduler)` -> {metrics: dict, jobs: list[dict], timeline: list[dict], ...}. Engines can return extra `batches`/`tokens`/`decisions` lists. Root provides common.py:
`gpu_devices(config)` -> list {id,node_id,type,memory_gb,speed,idle_watts,busy_watts};
`summarize(config,jobs,timeline,extra=None)` -> common metrics. Timeline interval dict: start,end,allocated_gpus,effective_gpus,queue_length,memory_used_gb (optional), network_wait_gpus (optional), other_overhead_gpus (optional). Allocated/effective are counts (not fractions). Rows: id,arrival_time,start_time (None if never),finish_time (None unfinished),status completed/running/waiting/not_arrived; other workload-specific fields freely added. Engine owns interval integration and passes complete [0,horizon or makespan] intervals, including idle intervals.

Common metrics: utilization=allocated GPU-seconds/(N*T), effective_utilization=effective GPU-seconds/(N*T), allocation_effectiveness=effective/allocated, idle_fraction, occupancy_effective_gap, duration_seconds, total_jobs, arrived_jobs, completed_jobs, unfinished_jobs (arrived only), not_arrived_jobs, completion_fraction, throughput_per_second, mean/p50/p95 queue wait/turnaround (completed only; counts explicit), memory_utilization, energy_kwh (GPU power + PUE proxy). No NaN, None for missing samples. Both target flags use simulation target.

Tests use unittest. Module imports work from this directory via `python3 -m gpu_experiments`. Root owns runner/CLI/common/database/docs; agents own their assigned modules and tests only.
