"""Shared resource identities and time-integrated metrics (all times in seconds)."""
from __future__ import annotations

import math
from statistics import mean


EPS = 1e-9


def gpu_devices(config):
    devices = []
    for node in config['cluster']['nodes']:
        for i in range(node['gpus']):
            devices.append({
                'id': f"{node['id']}/gpu-{i}", 'node_id': node['id'],
                'type': node.get('type', 'generic'),
                'memory_gb': node.get('memory_gb', 80.0),
                'speed': node.get('speed', 1.0),
                'idle_watts': node.get('idle_watts', 50.0),
                'busy_watts': node.get('busy_watts', 300.0),
            })
    return devices


def percentile(values, q):
    """Linearly interpolated empirical quantile; None for no observations."""
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] * (hi - pos) + values[hi] * (pos - lo) if lo != hi else values[lo]


def distribution(values, prefix):
    return {f'mean_{prefix}': mean(values) if values else None,
            f'p50_{prefix}': percentile(values, .5),
            f'p95_{prefix}': percentile(values, .95)}


def summarize(config, jobs, timeline, extra=None):
    """Integrate piecewise-constant resource counts, never average event samples.

    Latency statistics are completed-only; unfinished counts remain prominent.
    Memory occupancy is a separate quantity and is never used as GPU utilization.
    """
    devices = gpu_devices(config)
    n = len(devices)
    duration = timeline[-1]['end'] if timeline else 0.0
    capacity = n * duration
    allocated = effective = network = overhead = queue_area = memory_time = energy_ws = 0.0
    peak_queue = peak_memory = 0.0
    previous = 0.0
    idle_power = sum(d['idle_watts'] for d in devices)
    dynamic_power = sum(d['busy_watts'] - d['idle_watts'] for d in devices) / n
    for interval in timeline:
        start, end = interval['start'], interval['end']
        if abs(start - previous) > 1e-6 or end < start:
            raise ValueError('Timeline must cover a contiguous interval starting at zero')
        previous = end
        dt = end - start
        a, e = interval['allocated_gpus'], interval['effective_gpus']
        if not (math.isfinite(a) and math.isfinite(e) and -EPS <= e <= a + EPS and a <= n + EPS):
            raise ValueError('Invalid GPU accounting: expected 0 <= effective <= allocated <= capacity')
        allocated += a * dt
        effective += e * dt
        network += interval.get('network_wait_gpus', 0.0) * dt
        overhead += interval.get('other_overhead_gpus', max(0.0, a-e-interval.get('network_wait_gpus', 0.0))) * dt
        queue_area += interval['queue_length'] * dt
        mem = interval.get('memory_used_gb', 0.0)
        memory_time += mem * dt
        peak_memory = max(peak_memory, mem)
        peak_queue = max(peak_queue, interval['queue_length'])
        energy_ws += interval.get('power_watts', idle_power + dynamic_power * a) * dt
    completed = [j for j in jobs if j['status'] == 'completed']
    arrived = [j for j in jobs if j['status'] != 'not_arrived']
    waiting = [j for j in jobs if j['status'] == 'waiting']
    running = [j for j in jobs if j['status'] == 'running']
    starts = [j for j in arrived if j.get('start_time') is not None]
    waits = [j['start_time'] - j['arrival_time'] for j in completed]
    turnarounds = [j['finish_time'] - j['arrival_time'] for j in completed]
    ratio = lambda value, denom: value / denom if denom else 0.0
    util, eff = ratio(allocated, capacity), ratio(effective, capacity)
    target = config['simulation']['target_utilization']
    metrics = {
        'duration_seconds': duration, 'gpu_count': n,
        'utilization': util, 'effective_utilization': eff,
        'allocation_effectiveness': ratio(effective, allocated),
        'idle_fraction': 1-util if duration else 0.0,
        'occupancy_effective_gap': util-eff,
        'network_wait_fraction': ratio(network, capacity),
        'other_overhead_fraction': ratio(overhead, capacity),
        'allocated_gpu_seconds': allocated, 'effective_gpu_seconds': effective,
        'available_gpu_seconds': capacity,
        'target_utilization': target, 'utilization_target_met': util >= target,
        'effective_utilization_target_met': eff >= target,
        'total_jobs': len(jobs), 'arrived_jobs': len(arrived),
        'completed_jobs': len(completed), 'unfinished_jobs': len(arrived)-len(completed),
        'waiting_jobs': len(waiting), 'running_jobs': len(running),
        'not_arrived_jobs': len(jobs)-len(arrived),
        'completion_fraction': ratio(len(completed), len(arrived)),
        'throughput_per_second': ratio(len(completed), duration),
        'latency_sample_count': len(completed), 'started_jobs': len(starts),
        'mean_queue_length': ratio(queue_area, duration), 'peak_queue_length': peak_queue,
        'memory_utilization': ratio(memory_time, sum(d['memory_gb'] for d in devices)*duration),
        'peak_memory_used_gb': peak_memory,
        'gpu_energy_kwh': energy_ws / 3_600_000,
        'energy_kwh': energy_ws * config['cluster']['cooling']['pue'] / 3_600_000,
        'energy_per_completed_job_kwh': (energy_ws * config['cluster']['cooling']['pue'] / 3_600_000 / len(completed)) if completed else None,
    }
    metrics.update(distribution(waits, 'queue_wait_seconds'))
    metrics.update(distribution(turnarounds, 'turnaround_seconds'))
    metrics['oldest_unfinished_age_seconds'] = max((duration-j['arrival_time'] for j in arrived if j['status'] != 'completed'), default=0.0)
    metrics['waiting_job_age_seconds_sum'] = sum(duration-j['arrival_time'] for j in waiting)
    if extra:
        metrics.update(extra)
    return metrics
