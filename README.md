# CS/EE 143 GPU scheduling project

The active simulator is in **`actual experiments/`**. Start with its README and
the root **AGENTS.md** for research context and coding-agent instructions.

```bash
cd "actual experiments"
python3 -m pip install -r requirements.txt
python3 -m gpu_experiments run configs/training_mixed.yaml --output results/my_mixed --plot
python3 -m unittest discover -s tests -v
```

The completed package is now installed in this Mac project. The original
implementation remains in `old code/`; the earlier partial rebuild is preserved
in a timestamped `actual experiments - previous ...` folder. Use
`actual experiments/` for all new work. See INSTALL.md for installation context.

Research question: when can scheduling reach **70% effective GPU utilization**,
and what are the costs in queueing, latency and throughput? The four original
training scenarios preserve the parameter sheet's workload distributions.
Handoff scenarios add heterogeneous training, request-level inference and GPU
database queries. All example measurements are synthetic.
