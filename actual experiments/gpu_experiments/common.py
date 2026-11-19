"""Shared resource identities and interval-integrated metrics; times are seconds."""
from __future__ import annotations

import math
from statistics import mean


EPS = 1e-9  # Compatibility for policy modules; never use to advance simulation time.


def _finite(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be {"positive" if positive else "nonnegative"}')
    return value


def _tolerance(*values):
    return 8 * max((math.ulp(float(value)) for value in values), default=0.0)


def gpu_devices(config):
    """Expand node specifications into individual devices without pooling memory."""
    devices = []
    identifiers = set()
    for node in config['cluster']['nodes']:
        count = node['gpus']
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError('Node gpus must be a positive integer')
        if not isinstance(node['id'], str) or not node['id'].strip() or node['id'] in identifiers:
            raise ValueError('Node IDs must be unique nonempty strings')
        identifiers.add(node['id'])
        memory = _finite(node.get('memory_gb', 80.0), 'GPU memory_gb', positive=True)
        speed = _finite(node.get('speed', 1.0), 'GPU speed', positive=True)
        idle = _finite(node.get('idle_watts', 50.0), 'GPU idle_watts')
        busy = _finite(node.get('busy_watts', 300.0), 'GPU busy_watts')
        if busy < idle:
            raise ValueError('GPU busy_watts must be at least idle_watts')
        for i in range(count):
            devices.append({'id': f"{node['id']}/gpu-{i}", 'node_id': node['id'],
                            'type': node.get('type', 'generic'), 'memory_gb': memory,
                            'speed': speed, 'idle_watts': idle, 'busy_watts': busy})
    if not devices:
        raise ValueError('Cluster must contain at least one GPU')
    return devices


def percentile(values, q):
    """Linearly interpolated empirical quantile; None for no observations."""
    if not 0 <= q <= 1:
        raise ValueError('Quantile must be between zero and one')
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def distribution(values, prefix):
    return {f'mean_{prefix}': mean(values) if values else None,
            f'p50_{prefix}': percentile(values, .5),
            f'p95_{prefix}': percentile(values, .95)}


def summarize(config, jobs, timeline, extra=None):
    """Integrate resource counts over time, including initial and final idle time.

    GPU busy occupancy and modeled arithmetic-active GPU time have the same
    capacity-time denominator. Memory occupancy remains a separate measurement.
    Latency distributions use completed jobs only and expose their sample count.
    Invalid or incomplete accounting fails before NaN can enter an output file.
    """
    devices = gpu_devices(config)
    n = len(devices)
    memory_capacity = math.fsum(d['memory_gb'] for d in devices)
    duration = _finite(timeline[-1]['end'], 'Timeline end') if timeline else 0.0
    capacity = n * duration
    target = _finite(config['simulation']['target_utilization'], 'target_utilization')
    if target > 1:
        raise ValueError('target_utilization must be at most one')
    pue = _finite(config['cluster']['cooling']['pue'], 'PUE', positive=True)
    if pue < 1:
        raise ValueError('PUE must be at least one')
    allocated = effective = network = overhead = queue_area = memory_time = energy_ws = 0.0
    peak_queue = peak_memory = 0.0
    previous = 0.0
    idle_power = math.fsum(d['idle_watts'] for d in devices)
    dynamic_power = math.fsum(d['busy_watts'] - d['idle_watts'] for d in devices) / n
    for interval in timeline:
        start = _finite(interval['start'], 'Timeline start')
        end = _finite(interval['end'], 'Timeline end')
        if abs(start - previous) > _tolerance(start, previous) or end < start:
            raise ValueError('Timeline must cover a contiguous interval starting at zero')
        previous = end
        dt = end - start
        a = _finite(interval['allocated_gpus'], 'allocated_gpus')
        e = _finite(interval['effective_gpus'], 'effective_gpus')
        tolerance = _tolerance(a, e, n)
        if e > a + tolerance or a > n + tolerance:
            raise ValueError('Invalid GPU accounting: expected 0 <= effective <= allocated <= capacity')
        # Roundoff at a resource bound is absorbed once, not used as spare capacity.
        a, e = min(a, n), min(e, a)
        net = _finite(interval.get('network_wait_gpus', 0.0), 'network_wait_gpus')
        other = _finite(interval.get('other_overhead_gpus', max(0.0, a-e-net)),
                        'other_overhead_gpus')
        if abs(e + net + other - a) > _tolerance(a, e, net, other):
            raise ValueError('GPU time must conserve allocated = effective + network wait + other overhead')
        queue = _finite(interval['queue_length'], 'queue_length')
        mem = _finite(interval.get('memory_used_gb', 0.0), 'memory_used_gb')
        if mem > memory_capacity + _tolerance(mem, memory_capacity):
            raise ValueError('Memory accounting exceeds cluster capacity')
        power = _finite(interval.get('power_watts', idle_power + dynamic_power * a), 'power_watts')
        allocated += a * dt
        effective += e * dt
        network += net * dt
        overhead += other * dt
        queue_area += queue * dt
        memory_time += mem * dt
        peak_memory, peak_queue = max(peak_memory, mem), max(peak_queue, queue)
        energy_ws += power * dt
    for value in [capacity, allocated, effective, network, overhead, queue_area, memory_time, energy_ws]:
        _finite(value, 'Integrated metric')
    valid_states = {'completed', 'waiting', 'running', 'not_arrived'}
    for job in jobs:
        if job['status'] not in valid_states:
            raise ValueError(f"Unknown job status: {job['status']!r}")
        arrival = _finite(job['arrival_time'], 'Job arrival_time')
        if job['status'] == 'completed':
            start = _finite(job['start_time'], 'Completed job start_time')
            finish = _finite(job['finish_time'], 'Completed job finish_time')
            if start < arrival or finish < start or finish > duration:
                raise ValueError('Completed job timestamps lie outside its execution window')
        elif job['status'] != 'not_arrived' and arrival > duration:
            raise ValueError('Arrived job has a future arrival_time')
    completed = [j for j in jobs if j['status'] == 'completed']
    arrived = [j for j in jobs if j['status'] != 'not_arrived']
    waiting = [j for j in jobs if j['status'] == 'waiting']
    running = [j for j in jobs if j['status'] == 'running']
    starts = [j for j in arrived if j.get('start_time') is not None]
    waits = [j['start_time'] - j['arrival_time'] for j in completed]
    turnarounds = [j['finish_time'] - j['arrival_time'] for j in completed]
    ratio = lambda value, denom: value / denom if denom else 0.0
    util, eff = ratio(allocated, capacity), ratio(effective, capacity)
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
        'memory_utilization': ratio(memory_time, memory_capacity*duration),
        'peak_memory_used_gb': peak_memory,
        'gpu_energy_kwh': energy_ws / 3_600_000,
        'energy_kwh': energy_ws * pue / 3_600_000,
        'energy_per_completed_job_kwh': energy_ws*pue/3_600_000/len(completed) if completed else None,
    }
    metrics.update(distribution(waits, 'queue_wait_seconds'))
    metrics.update(distribution(turnarounds, 'turnaround_seconds'))
    metrics['oldest_unfinished_age_seconds'] = max(
        (duration-j['arrival_time'] for j in arrived if j['status'] != 'completed'), default=0.0)
    metrics['waiting_job_age_seconds_sum'] = sum(duration-j['arrival_time'] for j in waiting)
    if extra:
        metrics.update(extra)
    return metrics
