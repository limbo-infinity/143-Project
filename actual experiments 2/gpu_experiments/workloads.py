"""Seeded synthetic workloads, with paired job attributes across arrival patterns.

Generators receive normalized seconds configs from config.load_config. Jobs in
mixed and bursty share exactly the same attribute RNG stream and shuffle. Only
arrival times differ. Separate arrival randomness also makes load sweeps paired.
"""
from __future__ import annotations

import copy
import random


def _sample_duration(rng: random.Random, bounds: list, quantum: float) -> float:
    """Inclusive uniform discrete durations, e.g. exactly integer minutes."""
    low, high = bounds
    steps = round((high - low) / quantum)
    return low + rng.randint(0, steps) * quantum


def generate_workload(config: dict, seed: int) -> list[dict]:
    """Return fresh job dictionaries without mutating the normalized config."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    w = config['workload']
    if 'jobs' in w:
        return copy.deepcopy(w['jobs'])
    # Do not use hash(): process-randomized hashing would break reproducibility.
    attributes = random.Random(seed)
    arrivals = random.Random(seed + 104729)
    count, generator = w['count'], w['generator']
    jobs = []
    if generator in {'small', 'large', 'mixed', 'bursty'}:
        classes = (['small'] * count if generator == 'small' else
                   ['large'] * count if generator == 'large' else
                   ['small'] * w['small_count'] + ['large'] * (count - w['small_count']))
        for kind in classes:
            # GPU draw and duration draw are independent; duration already refers
            # to wall time at this requested GPU count, not single-GPU work.
            gpus = 1 if kind == 'small' else attributes.choice(w['large_gpu_choices'])
            duration = _sample_duration(attributes, w[kind + '_duration'], w['duration_quantum'])
            jobs.append({'duration': duration, 'gpus': gpus, 'job_class': kind})
        if generator in {'mixed', 'bursty'}:
            attributes.shuffle(jobs)
        for job in jobs:
            job.update(active_fraction=w['active_fraction'], memory_gb=w['memory_gb'],
                       communication_gb=w['communication_gb'], collective_steps=w['collective_steps'],
                       attained_service=0.0)
    elif generator == 'heterogeneous_training':
        for _ in range(count):
            profile = copy.deepcopy(attributes.choice(w['throughput_profiles']))
            work = attributes.uniform(*w['work'])
            jobs.append({'gpus': 1, 'work': work, 'throughput': profile,
                         'duration': work / max(profile.values()),
                         'active_fraction': w['active_fraction'], 'memory_gb': w['memory_gb'],
                         'communication_gb': 0.0, 'collective_steps': 0, 'attained_service': 0.0,
                         'job_class': 'heterogeneous_training'})
    elif generator == 'inference':
        for _ in range(count):
            jobs.append({'prompt_tokens': attributes.randint(*w['prompt_tokens']),
                         'output_tokens': attributes.randint(*w['output_tokens']),
                         'memory_gb': w['memory_gb'], 'ttft_slo': w['ttft_slo'], 'tbt_slo': w['tbt_slo']})
    elif generator == 'database':
        for _ in range(count):
            jobs.append({'duration': _sample_duration(attributes, w['duration'], w['duration_quantum']),
                         'weighted_memory': attributes.uniform(*w['weighted_memory']),
                         'compute_fraction': attributes.uniform(*w['compute_fraction']),
                         'active_fraction': w['active_fraction']})
    else:
        raise ValueError(f'Unknown generator {generator!r}')
    now = 0.0
    for index, job in enumerate(jobs):
        if generator == 'bursty':
            now = (index // w['burst_size']) * w['burst_interval']
        elif index:
            now += arrivals.expovariate(1.0 / w['mean_interarrival'])
        job['id'] = f'job-{index:04d}'
        job['arrival_time'] = now
    return jobs
