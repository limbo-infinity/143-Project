# Site A and Site B simulation results

Five paired seeds per policy. Each site uses a four-node, 32-GPU partition from the supplied YAML. The source inventories are 1,024 GPUs for Reno and 20,000 for Hohhot. These results describe synthetic partition workloads. The default equal-compute comparison holds compute speed constant and uses each profile's memory and network parameters.

| Scenario | Speed model | Site | Policy | Allocation | Effective | p95 turnaround (s) | 70% target runs |
|---|---|---|---|---:|---:|---:|---:|
| database | equal_compute | site-b-hohhot | multiqx | 82.63% | 48.61% | 21.362 | 0/5 |
| database | equal_compute | site-b-hohhot | fifo | 83.98% | 44.59% | 24.397 | 0/5 |
| large | equal_compute | site-a-reno | easy_backfill | 82.43% | 74.19% | 53999.661 | 4/5 |
| large | equal_compute | site-a-reno | sjf | 82.40% | 74.16% | 64280.015 | 4/5 |
| large | equal_compute | site-a-reno | fifo | 81.35% | 73.22% | 64833.040 | 4/5 |
| large | equal_compute | site-a-reno | tiresias_las | 82.82% | 74.54% | 53394.765 | 4/5 |
| network | equal_compute | site-b-hohhot | easy_backfill | 83.09% | 53.39% | 48888.292 | 0/5 |
| network | equal_compute | site-b-hohhot | easy_backfill_spread | 83.09% | 53.39% | 48888.292 | 0/5 |
| network | equal_compute | site-b-hohhot | sjf | 85.96% | 54.82% | 38029.360 | 0/5 |
| network | equal_compute | site-b-hohhot | fifo | 82.45% | 53.02% | 54200.325 | 0/5 |
| network | equal_compute | site-b-hohhot | tiresias_las | 87.44% | 55.50% | 44421.810 | 0/5 |
| mixed | equal_compute | site-b-hohhot | easy_backfill | 70.25% | 63.22% | 22068.979 | 2/5 |
| mixed | equal_compute | site-b-hohhot | sjf | 70.91% | 63.82% | 16305.578 | 2/5 |
| mixed | equal_compute | site-b-hohhot | fifo | 69.68% | 62.71% | 26524.509 | 2/5 |
| mixed | equal_compute | site-b-hohhot | tiresias_las | 71.60% | 64.44% | 22585.758 | 2/5 |
| network | fp16_peak_proxy | site-a-reno | easy_backfill | 14.09% | 5.59% | 3509.796 | 0/5 |
| network | fp16_peak_proxy | site-a-reno | easy_backfill_spread | 14.09% | 5.59% | 3509.796 | 0/5 |
| network | fp16_peak_proxy | site-a-reno | sjf | 14.48% | 5.59% | 3288.192 | 0/5 |
| network | fp16_peak_proxy | site-a-reno | fifo | 14.09% | 5.59% | 4092.226 | 0/5 |
| network | fp16_peak_proxy | site-a-reno | tiresias_las | 14.52% | 5.59% | 3288.143 | 0/5 |
| small | equal_compute | site-b-hohhot | easy_backfill | 62.24% | 56.01% | 614.219 | 0/5 |
| small | equal_compute | site-b-hohhot | sjf | 62.00% | 55.80% | 622.165 | 0/5 |
| small | equal_compute | site-b-hohhot | fifo | 62.24% | 56.01% | 614.219 | 0/5 |
| small | equal_compute | site-b-hohhot | tiresias_las | 62.24% | 56.01% | 614.219 | 0/5 |
| inference | equal_compute | site-a-reno | slai | 69.20% | 30.57% | 0.271 | 0/5 |
| inference | equal_compute | site-a-reno | fifo | 67.44% | 29.21% | 0.301 | 0/5 |
| inference | equal_compute | site-a-reno | rad | 66.84% | 28.79% | 0.308 | 0/5 |
| network | fp16_peak_proxy | site-b-hohhot | easy_backfill | 83.09% | 53.39% | 48888.292 | 0/5 |
| network | fp16_peak_proxy | site-b-hohhot | easy_backfill_spread | 83.09% | 53.39% | 48888.292 | 0/5 |
| network | fp16_peak_proxy | site-b-hohhot | sjf | 85.96% | 54.82% | 38029.360 | 0/5 |
| network | fp16_peak_proxy | site-b-hohhot | fifo | 82.45% | 53.02% | 54200.325 | 0/5 |
| network | fp16_peak_proxy | site-b-hohhot | tiresias_las | 87.44% | 55.50% | 44421.810 | 0/5 |
| inference | equal_compute | site-b-hohhot | slai | 74.50% | 33.20% | 0.227 | 0/5 |
| inference | equal_compute | site-b-hohhot | fifo | 71.32% | 31.04% | 0.232 | 0/5 |
| inference | equal_compute | site-b-hohhot | rad | 72.50% | 31.26% | 0.236 | 0/5 |
| bursty | equal_compute | site-a-reno | easy_backfill | 70.19% | 63.17% | 26374.430 | 1/5 |
| bursty | equal_compute | site-a-reno | sjf | 70.76% | 63.69% | 19781.634 | 1/5 |
| bursty | equal_compute | site-a-reno | fifo | 69.27% | 62.35% | 30379.256 | 1/5 |
| bursty | equal_compute | site-a-reno | tiresias_las | 71.43% | 64.29% | 23075.991 | 1/5 |
| network | equal_compute | site-a-reno | easy_backfill | 74.51% | 61.06% | 31472.215 | 1/5 |
| network | equal_compute | site-a-reno | easy_backfill_spread | 74.51% | 61.06% | 31472.215 | 1/5 |
| network | equal_compute | site-a-reno | sjf | 76.42% | 62.51% | 24134.757 | 1/5 |
| network | equal_compute | site-a-reno | fifo | 74.43% | 60.99% | 33796.299 | 1/5 |
| network | equal_compute | site-a-reno | tiresias_las | 77.27% | 63.10% | 25767.328 | 1/5 |
| database | equal_compute | site-a-reno | multiqx | 74.36% | 58.23% | 17.355 | 0/5 |
| database | equal_compute | site-a-reno | fifo | 74.36% | 58.23% | 17.355 | 0/5 |
| large | equal_compute | site-b-hohhot | easy_backfill | 82.43% | 74.19% | 53999.661 | 4/5 |
| large | equal_compute | site-b-hohhot | sjf | 82.40% | 74.16% | 64280.015 | 4/5 |
| large | equal_compute | site-b-hohhot | fifo | 81.35% | 73.22% | 64833.040 | 4/5 |
| large | equal_compute | site-b-hohhot | tiresias_las | 82.82% | 74.54% | 53394.765 | 4/5 |
| mixed | equal_compute | site-a-reno | easy_backfill | 70.25% | 63.22% | 22068.979 | 2/5 |
| mixed | equal_compute | site-a-reno | sjf | 70.91% | 63.82% | 16305.578 | 2/5 |
| mixed | equal_compute | site-a-reno | fifo | 69.68% | 62.71% | 26524.509 | 2/5 |
| mixed | equal_compute | site-a-reno | tiresias_las | 71.60% | 64.44% | 22585.758 | 2/5 |
| bursty | equal_compute | site-b-hohhot | easy_backfill | 70.19% | 63.17% | 26374.430 | 1/5 |
| bursty | equal_compute | site-b-hohhot | sjf | 70.76% | 63.69% | 19781.634 | 1/5 |
| bursty | equal_compute | site-b-hohhot | fifo | 69.27% | 62.35% | 30379.256 | 1/5 |
| bursty | equal_compute | site-b-hohhot | tiresias_las | 71.43% | 64.29% | 23075.991 | 1/5 |
| small | equal_compute | site-a-reno | easy_backfill | 62.24% | 56.01% | 614.219 | 0/5 |
| small | equal_compute | site-a-reno | sjf | 62.00% | 55.80% | 622.165 | 0/5 |
| small | equal_compute | site-a-reno | fifo | 62.24% | 56.01% | 614.219 | 0/5 |
| small | equal_compute | site-a-reno | tiresias_las | 62.24% | 56.01% | 614.219 | 0/5 |

Verified 310 completed runs with paired inputs and bounded GPU accounting.

The FP16 peak-proxy sensitivity uses the supplied 5.0/0.376 speed ratio for B200. Peak specifications supply a hypothetical speed multiplier and require application calibration. Power uses supplied maximum TDP, assumed 50 W idle/GPU and common PUE 1.2. Thermal thresholds, rack limits, site power caps and detailed fabric topology are recorded as source metadata and have no dynamic model in these runs.

Run again from the active simulator directory:

```bash
python3 -m gpu_experiments.site_study studies/datacenters.yaml --output results/datacenters_new
```

## Reading these results

- Equal-speed baseline training produces the same performance at both sites because those cases have no modeled communication and their 32 GB/GPU requests fit both memories. This confirms the controlled comparison.
- With EASY packed network scheduling, Reno reaches 61.06% effective utilization versus Hohhot 53.39%. Its mean per-seed p95 turnaround is 8.74 hours versus 13.58 hours. The supplied faster fabric improves useful progress while allocation utilization falls from 83.09% to 74.51%.
- Under MultiQx query admission, Reno reaches 58.23% effective utilization versus Hohhot 48.61%, with mean p95 turnaround 17.36 seconds versus 21.36 seconds. Larger modeled device memory accommodates more concurrent queries.
- In this inference experiment Hohhot has the lower mean TTFT. SLAI gives 45.01 ms on Hohhot versus 55.47 ms on Reno. The simulator assigns prefills greedily in replica order, and tighter memory changes batch and replica placement. This outcome depends on that batching model and the common service rates. SLAI also has small nonzero observed inter-token SLO miss fractions, about 0.091% and 0.061%, respectively.
- EASY pack and spread tie in the network study because 16/32-GPU gangs necessarily span nodes, and the abstract fabric model distinguishes only same-node versus cross-node communication. It cannot resolve finer topology effects.
- The optional FP16 peak-proxy scenario lowers Reno effective utilization to 5.59% with EASY, since the fixed offered work is processed much faster. Mean p95 turnaround falls to 0.975 hours. Interpret latency and completed work alongside utilization when changing assumed GPU speed.

## Evidence and reproducibility

All 310 runs completed every job. All GPU-time accounting conserves idle, effective, network-wait and other overhead fractions. All 86 unit/integration tests pass. The comparison CSV includes across-seed sample standard deviations. `site_paired_differences.csv` gives Reno minus Hohhot for each matched scenario, speed assumption, scheduler and seed. All inputs and policy decisions are retained under `runs/`.

The original site/hardware YAMLs are supplied project assumptions and have not been independently calibrated here. Every main result uses four nodes from each source inventory, with equal compute speed. The source thermal limits, facility power caps and HBM bandwidth do not have additional dynamic effects beyond the explicitly documented model.

![Effective utilization by site and policy](datacenter_comparison.png)

See [the study assumptions](DATACENTER_STUDY.md) for source-to-simulator mapping.
