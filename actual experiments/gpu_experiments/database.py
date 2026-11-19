"""Memory-aware query admission with bounded, continuously shared GPU compute."""
from __future__ import annotations

import math
from copy import deepcopy
from .common import gpu_devices, summarize, distribution


def _number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be {"positive" if positive else "nonnegative"}')
    return value


def _fits(amount, capacity):
    """Only absorb floating-point roundoff at the original budget scale."""
    return amount <= capacity + 8 * max(math.ulp(float(amount)), math.ulp(float(capacity)))


def multiqx_admission(waiting_queries, free_memory, max_concurrent=4):
    """Pure handoff contract; stable arrival order, remaining memory and slots."""
    _number(free_memory, 'free_memory')
    if isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int) or max_concurrent < 0:
        raise ValueError('max_concurrent must be a nonnegative integer')
    seen = set()
    for query in waiting_queries:
        identifier = query.get('id')
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError('Query IDs must be unique nonempty strings')
        seen.add(identifier)
        _number(query['arrival_time'], 'arrival_time')
        _number(query['weighted_memory'], 'weighted_memory', positive=True)
    selected, amounts = [], []
    for query in sorted(waiting_queries, key=lambda j: j['arrival_time']):
        if len(selected) >= max_concurrent:
            break
        total = math.fsum([*amounts, query['weighted_memory']])
        if _fits(total, free_memory):
            selected.append(query['id'])
            amounts.append(query['weighted_memory'])
    return selected


def simulate(config, jobs, scheduler):
    """Simulate fixed-memory queries to drain or an exact observation cutoff.

    Each query's uncontended compute demand is compute_fraction. On a GPU with
    total demand D, progress rates are multiplied by min(1, 1/D). This bounds
    useful compute without treating concurrent query runtime as free. The model
    is synthetic and has no operator-level memory changes or swapping.
    """
    devices = gpu_devices(config)
    device_map = {d['id']: d for d in devices}
    name = scheduler['name']
    if name not in {'fifo', 'multiqx'}:
        raise ValueError(f'Unsupported database scheduler: {name}')
    rows = deepcopy(jobs)
    by_id = {}
    for job in rows:
        identifier = job.get('id')
        if not isinstance(identifier, str) or not identifier.strip() or identifier in by_id:
            raise ValueError('Duplicate or invalid query IDs')
        by_id[identifier] = job
        _number(job['arrival_time'], 'arrival_time')
        _number(job['duration'], 'duration', positive=True)
        _number(job['weighted_memory'], 'weighted_memory', positive=True)
        _number(job['compute_fraction'], 'compute_fraction', positive=True)
        _number(job['active_fraction'], 'active_fraction')
        if job['compute_fraction'] > 1 or job['active_fraction'] > 1:
            raise ValueError('compute_fraction and active_fraction must be at most one')
        if not any(_fits(job['weighted_memory'], d['memory_gb']) for d in devices):
            raise ValueError(f'Query {identifier} cannot fit any GPU memory')
        job.update(start_time=None, finish_time=None, status='not_arrived',
                   remaining_duration=job['duration'], gpu_id=None)
    rows.sort(key=lambda j: j['arrival_time'])
    limit = config.get('model', {}).get('max_concurrent', 4)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError('model.max_concurrent must be a positive integer')
    horizon = config['simulation'].get('horizon')
    if horizon is not None:
        _number(horizon, 'horizon', positive=True)
    factor = _number(config['cluster']['cooling']['compute_factor'], 'compute_factor', positive=True)
    if factor > 1:
        raise ValueError('compute_factor must be at most one')
    active = {d['id']: [] for d in devices}
    t = 0.0
    timeline, decisions = [], []

    def waiting():
        return [j for j in rows if j['status'] == 'waiting']

    def launch(job, device):
        job.update(start_time=t, status='running', gpu_id=device['id'])
        active[device['id']].append(job)
        decisions.append({'time': t, 'action': 'start', 'id': job['id'], 'gpu_id': device['id']})

    def admit():
        if name == 'fifo':
            for job in waiting():
                eligible = [d for d in devices if len(active[d['id']]) < limit and _fits(
                    math.fsum([q['weighted_memory'] for q in active[d['id']]] + [job['weighted_memory']]),
                    d['memory_gb'])]
                if not eligible:
                    break
                launch(job, eligible[0])
        else:
            for device in devices:
                running = active[device['id']]
                memory = max(0.0, device['memory_gb'] - math.fsum(q['weighted_memory'] for q in running))
                ids = multiqx_admission(waiting(), memory, limit-len(running))
                # Check the total against the original capacity before committing.
                total = math.fsum([q['weighted_memory'] for q in running]
                                  + [by_id[identifier]['weighted_memory'] for identifier in ids])
                if not _fits(total, device['memory_gb']):
                    raise ValueError('Query admission exceeds per-device memory capacity')
                for identifier in ids:
                    launch(by_id[identifier], device)

    while True:
        for job in rows:
            if job['status'] == 'not_arrived' and job['arrival_time'] <= t:
                job['status'] = 'waiting'
        for device in devices:
            for job in list(active[device['id']]):
                if job['remaining_duration'] == 0:
                    job.update(finish_time=t, status='completed')
                    active[device['id']].remove(job)
                    decisions.append({'time': t, 'action': 'complete', 'id': job['id'], 'gpu_id': device['id']})
        if horizon is not None and t >= horizon:
            break
        admit()
        if horizon is None and all(j['status'] == 'completed' for j in rows):
            break
        rates, finishes = {}, {}
        allocated, effective, memory, power, concurrency = 0, 0.0, 0.0, 0.0, 0
        for device in devices:
            running = active[device['id']]
            demand = math.fsum(j['compute_fraction'] for j in running)
            share = min(1.0, 1.0/demand) if demand else 1.0
            allocated += bool(running)
            effective += share * math.fsum(j['compute_fraction']*j['active_fraction'] for j in running)
            memory += math.fsum(j['weighted_memory'] for j in running)
            concurrency += len(running)
            power += device['busy_watts'] if running else device['idle_watts']
            for job in running:
                rate = share*device['speed']*factor
                finish = t + job['remaining_duration']/rate
                if not math.isfinite(finish) or finish <= t:
                    raise ValueError('Query completion cannot be represented at the current time scale')
                rates[job['id']], finishes[job['id']] = rate, finish
        events = [j['arrival_time'] for j in rows if j['status'] == 'not_arrived'] + list(finishes.values())
        if horizon is not None:
            events.append(horizon)
        if not events:
            raise RuntimeError('Database simulation deadlocked with unadmitted work')
        end = min(events)
        if not math.isfinite(end) or end <= t:
            raise RuntimeError('Database simulation failed to advance')
        timeline.append({'start': t, 'end': end, 'allocated_gpus': allocated,
                         'effective_gpus': effective, 'queue_length': len(waiting()),
                         'memory_used_gb': memory, 'concurrent_queries': concurrency,
                         'power_watts': power})
        for job in rows:
            if job['status'] == 'running':
                if finishes[job['id']] == end:
                    job['remaining_duration'] = 0.0
                else:
                    # Preserve positive work at an earlier arrival or horizon,
                    # even if subtractive cancellation rounds progress to zero.
                    remaining = job['remaining_duration']-(end-t)*rates[job['id']]
                    if remaining <= 0:
                        remaining = (finishes[job['id']]-end)*rates[job['id']]
                    job['remaining_duration'] = remaining
        t = end
    durations = [j['finish_time']-j['start_time'] for j in rows if j['status'] == 'completed']
    slowdowns = [(j['finish_time']-j['arrival_time']) /
                 (j['duration']/(device_map[j['gpu_id']]['speed']*factor))
                 for j in rows if j['status'] == 'completed']
    extra = {'mean_concurrent_queries': sum((x['end']-x['start'])*x['concurrent_queries'] for x in timeline)/t if t else 0.0,
             'peak_concurrent_queries': max((x['concurrent_queries'] for x in timeline), default=0)}
    extra.update(distribution(durations, 'execution_seconds'))
    extra.update(distribution(slowdowns, 'slowdown'))
    return {'metrics': summarize(config, rows, timeline, extra), 'jobs': rows,
            'timeline': timeline, 'decisions': decisions}
