"""Memory-aware query admission with bounded shared GPU compute capacity."""
from __future__ import annotations

from copy import deepcopy
from .common import EPS, gpu_devices, summarize, distribution


def multiqx_admission(waiting_queries, free_memory, max_concurrent=4):
    """Pure handoff admission contract: skip non-fitting queries in arrival order."""
    selected = []
    for query in sorted(waiting_queries, key=lambda j: (j['arrival_time'], j['id'])):
        if len(selected) >= max_concurrent:
            break
        if query['weighted_memory'] <= free_memory + EPS:
            selected.append(query['id'])
            free_memory -= query['weighted_memory']
    return selected


def simulate(config, jobs, scheduler):
    devices = gpu_devices(config)
    name = scheduler['name']
    if name not in {'fifo', 'multiqx'}:
        raise ValueError(f'Unsupported database scheduler: {name}')
    rows = deepcopy(jobs)
    by_id = {j['id']: j for j in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate query IDs')
    for j in rows:
        if not any(j['weighted_memory'] <= d['memory_gb'] + EPS for d in devices):
            raise ValueError(f"Query {j['id']} cannot fit any GPU memory")
        j.update(start_time=None, finish_time=None, status='not_arrived',
                 remaining_duration=j['duration'], gpu_id=None)
    rows.sort(key=lambda j: (j['arrival_time'], j['id']))
    limit = config.get('model', {}).get('max_concurrent', 4)
    active = {d['id']: [] for d in devices}
    horizon = config['simulation'].get('horizon')
    factor = config['cluster']['cooling']['compute_factor']
    t = 0.0
    timeline, decisions = [], []

    def waiting():
        return [j for j in rows if j['status'] == 'waiting']

    def admit():
        candidates = waiting()
        if name == 'fifo':
            for j in candidates:
                eligible = [d for d in devices if len(active[d['id']]) < limit and
                            sum(q['weighted_memory'] for q in active[d['id']]) + j['weighted_memory'] <= d['memory_gb'] + EPS]
                if not eligible:
                    break
                launch(j, eligible[0])
        else:
            # Pack queries on the earliest eligible GPU; use total remaining slots.
            for d in devices:
                running = active[d['id']]
                memory = d['memory_gb'] - sum(q['weighted_memory'] for q in running)
                ids = multiqx_admission(waiting(), memory, limit-len(running))
                for jid in ids:
                    launch(by_id[jid], d)

    def launch(j, d):
        j.update(start_time=t, status='running', gpu_id=d['id'])
        active[d['id']].append(j)
        decisions.append({'time': t, 'action': 'start', 'id': j['id'], 'gpu_id': d['id']})

    while True:
        for j in rows:
            if j['status'] == 'not_arrived' and j['arrival_time'] <= t + EPS:
                j['status'] = 'waiting'
        for d in devices:
            for j in list(active[d['id']]):
                if j['remaining_duration'] <= EPS:
                    j.update(remaining_duration=0.0, finish_time=t, status='completed')
                    active[d['id']].remove(j)
        if horizon is not None and t >= horizon - EPS:
            break
        admit()
        if horizon is None and all(j['status'] == 'completed' for j in rows):
            break
        rates, allocated, effective, memory, power, concurrency = {}, 0, 0.0, 0.0, 0.0, 0
        for d in devices:
            running = active[d['id']]
            demand = sum(j['compute_fraction'] for j in running)
            share = min(1.0, 1.0/demand) if demand else 1.0
            allocated += bool(running)
            effective += share * sum(j['compute_fraction']*j['active_fraction'] for j in running)
            memory += sum(j['weighted_memory'] for j in running)
            concurrency += len(running)
            power += d['busy_watts'] if running else d['idle_watts']
            for j in running:
                rates[j['id']] = share*d['speed']*factor
        events = [j['arrival_time'] for j in rows if j['status'] == 'not_arrived']
        events += [t+j['remaining_duration']/rates[j['id']] for j in rows if j['status'] == 'running']
        if horizon is not None:
            events.append(horizon)
        if not events:
            raise RuntimeError('Database simulation deadlocked with unadmitted work')
        end = min(events)
        if end <= t:
            raise RuntimeError('Database simulation failed to advance')
        timeline.append({'start': t, 'end': end, 'allocated_gpus': allocated,
                         'effective_gpus': effective, 'queue_length': len(waiting()),
                         'memory_used_gb': memory, 'concurrent_queries': concurrency,
                         'power_watts': power})
        for j in rows:
            if j['status'] == 'running':
                j['remaining_duration'] = max(0.0, j['remaining_duration']-(end-t)*rates[j['id']])
        t = end
    durations = [j['finish_time']-j['start_time'] for j in rows if j['status'] == 'completed']
    slowdowns = [(j['finish_time']-j['arrival_time'])/j['duration'] for j in rows if j['status'] == 'completed']
    extra = {'mean_concurrent_queries': sum((x['end']-x['start'])*x['concurrent_queries'] for x in timeline)/t if t else 0.0,
             'peak_concurrent_queries': max((x['concurrent_queries'] for x in timeline), default=0)}
    extra.update(distribution(durations, 'execution_seconds'))
    extra.update(distribution(slowdowns, 'slowdown'))
    return {'metrics': summarize(config, rows, timeline, extra), 'jobs': rows,
            'timeline': timeline, 'decisions': decisions}
