# GPU Scheduling: Simulation Workload Parameters

## Shared parameters

- Cluster: **8 identical GPUs**
- Jobs per scenario: **100**
- Time units: **minutes**
- First arrival: **time 0**
- Each job receives all requested GPUs together and holds them until completion.
- Job duration is fixed for its specified GPU count.
- All values are **synthetic assumptions**, not measured industry runtimes.

## Workload scenarios

| Scenario | GPUs required per job | Job duration | Arrival pattern |
|---|---|---|---|
| **Small jobs** | 1 | Random integer, 2–10 min | Exponential gaps; average **0.94 min** |
| **Large jobs** | 4 or 8, equally likely | Random integer, 60–180 min | Exponential gaps; average **112.5 min** |
| **Mixed jobs** | 75 small jobs requesting 1 GPU; 25 large jobs requesting 4 or 8 GPUs, equally likely | Small: 2–10 min; large: 60–180 min | Shuffle jobs; exponential gaps averaging **28.83 min** |
| **Bursty jobs** | Same jobs as mixed scenario | Same durations as mixed scenario | **10 jobs arrive simultaneously every 288.3 min**, starting at time 0 |

Sample durations uniformly within each inclusive range, independently of GPU count.

For bursty jobs, preserve the mixed dataset's job order, durations, and GPU requirements. Change **only arrival times**: the first 10 jobs arrive at time 0, the next 10 at time 288.3, and so on.

Each job record needs: `job_id`, `arrival_time_minutes`, `duration_minutes`, and `gpus_required`.

## Algorithms to compare

- FIFO
- Shortest-job-first
- Backfilling

Use the same generated dataset for each scheduler within a scenario.

## Metrics

- GPU allocation utilization
- Average queue wait time
- Average turnaround time (arrival to completion)
- 95th-percentile queue wait time

The arrival rates target approximately **80% offered load**, giving the schedulers enough work to test the **70% utilization goal**. Actual utilization is measured by the simulation, not guaranteed by these inputs.

GPU allocation utilization measures how much GPU capacity is assigned to jobs; it does not measure actual GPU compute activity.

