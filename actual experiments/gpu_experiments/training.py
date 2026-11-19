"""Nonpreemptive gang scheduling with an explicit compute/network time model.

``duration`` is a compute-phase wall time at the requested GPU count: it is
never divided by GPU count again. Communication is an optional additional cost.
Running jobs advance in normalized-work fractions, allowing shared-fabric cost
to change when another job starts or finishes. This averaged fluid model does
not simulate packets or individual training iterations.
"""
from __future__ import annotations

from copy import deepcopy
import math

from .common import gpu_devices, summarize


EPS = 1e-10
NAMES = {"fifo", "sjf", "easy_backfill", "tiresias_las", "gavel_greedy"}
PLACEMENTS = {"pack", "spread", "gavel_greedy"}


def _positive(value, label, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{label} must be {'nonnegative' if zero else 'positive'} and finite")


def _validate(jobs, devices, placement):
    ids = set()
    for job in jobs:
        jid = job.get("id")
        if not isinstance(jid, str) or not jid or jid in ids:
            raise ValueError("Training jobs must have unique nonempty string IDs")
        ids.add(jid)
        _positive(job.get("arrival_time", 0), f"{jid}.arrival_time", zero=True)
        count = job.get("gpus", 1)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"{jid}.gpus must be a positive integer")
        _positive(job.get("memory_gb", 0), f"{jid}.memory_gb", zero=True)
        _positive(job.get("duration", 1), f"{jid}.duration")
        _positive(job.get("communication_gb", 0), f"{jid}.communication_gb", zero=True)
        _positive(job.get("collective_steps", 0), f"{jid}.collective_steps", zero=True)
        _positive(job.get("attained_service", 0), f"{jid}.attained_service", zero=True)
        _positive(job.get("active_fraction", 1), f"{jid}.active_fraction", zero=True)
        if job.get("active_fraction", 1) > 1:
            raise ValueError(f"{jid}.active_fraction must be at most one")
        profiles = job.get("throughput")
        if profiles is not None:
            if count != 1 or not isinstance(profiles, dict) or not profiles:
                raise ValueError("Throughput profiles require one GPU per job and a nonempty mapping")
            for kind, value in profiles.items():
                _positive(value, f"{jid}.throughput.{kind}")
            _positive(job.get("work", 1), f"{jid}.work")
        elif placement == "gavel_greedy":
            raise ValueError("gavel_greedy requires one GPU per job and throughput profiles")
        if _placement(job, devices, set(), placement) is None:
            raise ValueError(f"Training job {jid!r} cannot fit the configured GPU/memory/types")


def _placement(job, devices, occupied, placement):
    """Choose actual GPU IDs; training allocations are exclusive."""
    profiles = job.get("throughput")
    eligible = [d for d in devices if d["id"] not in occupied
                and d["memory_gb"] + EPS >= job.get("memory_gb", 0)
                and (profiles is None or d["type"] in profiles)]
    count = job.get("gpus", 1)
    if len(eligible) < count:
        return None
    if placement == "gavel_greedy":
        if count != 1 or not profiles:
            raise ValueError("gavel_greedy supports only one-GPU jobs with throughput profiles")
        eligible.sort(key=lambda d: (-profiles[d["type"]], d["id"]))
        return [eligible[0]["id"]]
    groups = {}
    for device in eligible:
        groups.setdefault(device["node_id"], []).append(device)
    if placement == "pack":
        # Largest free node first minimizes node count for equal-sized GPU slots.
        ordered = sorted(groups.values(), key=lambda group: (-len(group), group[0]["node_id"]))
        return [d["id"] for group in ordered for d in group][:count]
    if placement == "spread":
        ordered = [groups[key] for key in sorted(groups)]
        chosen, index = [], 0
        while len(chosen) < count:
            for group in ordered:
                if index < len(group):
                    chosen.append(group[index]["id"])
                    if len(chosen) == count:
                        break
            index += 1
        return chosen
    raise ValueError(f"Unknown placement: {placement}")


def _cost(config, job, allocation, device_map):
    """Uncontended compute, latency, bandwidth times, and cross-node flag."""
    devices = [device_map[identifier] for identifier in allocation]
    factor = config["cluster"].get("cooling", {}).get("compute_factor", 1)
    profiles = job.get("throughput")
    if profiles is not None:
        compute = job.get("work", 1) / profiles[devices[0]["type"]] / factor
    else:
        compute = job["duration"] / min(d["speed"] for d in devices) / factor
    count = len(allocation)
    cross_node = len({d["node_id"] for d in devices}) > 1
    network = config["cluster"].get("network", {})
    if count == 1:
        return compute, 0.0, 0.0, False
    bandwidth = network.get("inter_node_gbps", 100) if cross_node else network.get("intra_node_gbps", 600)
    latency = 2 * (count - 1) * job.get("collective_steps", 0) * network.get("latency_us", 0) / 1e6
    transfer = 2 * (count - 1) / count * job.get("communication_gb", 0) * 8 / bandwidth
    return compute, latency, transfer, cross_node


def _running_record(config, job, allocation, device_map, remaining=1.0):
    compute, latency, transfer, cross_node = _cost(config, job, allocation, device_map)
    return {"job": job, "allocation": allocation, "remaining": remaining,
            "compute": compute, "latency": latency, "transfer": transfer, "cross_node": cross_node}


def _rates(config, running):
    sharing = config["cluster"].get("network", {}).get("contention", True)
    competitors = sum(r["cross_node"] and r["transfer"] > 0 for r in running)
    result = []
    for record in running:
        factor = competitors if sharing and record["cross_node"] and record["transfer"] > 0 else 1
        communication = record["latency"] + record["transfer"] * factor
        duration = record["compute"] + communication
        result.append((1 / duration, record["compute"] / duration, communication / duration))
    return result


def _occupied(running):
    return {identifier for r in running for identifier in r["allocation"]}


def _project_head_start(config, head, running, devices, placement):
    """Project releases using only already-running jobs and a possible candidate.

    Both baseline and candidate projections use dynamic network sharing. Future
    arrivals never enter this decision. A candidate may outlast the reservation
    if enough other resources release and its contention does not delay the head.
    """
    projected = [{**r, "allocation": list(r["allocation"])} for r in running]
    elapsed = 0.0
    while True:
        if _placement(head, devices, _occupied(projected), placement) is not None:
            return elapsed
        if not projected:
            return math.inf
        rates = _rates(config, projected)
        completion_deltas = [r["remaining"] / rate[0] for r, rate in zip(projected, rates)]
        dt = min(completion_deltas)
        elapsed += dt
        for record, rate, completion in zip(projected, rates, completion_deltas):
            record["remaining"] = (0.0 if completion <= dt else
                                   max(math.nextafter(0.0, 1.0), record["remaining"] - dt * rate[0]))
        projected = [r for r in projected if r["remaining"] > 0]


def _select(config, waiting, running, devices, device_map, scheduler, placement):
    if not waiting:
        return None
    occupied = _occupied(running)
    feasible = []
    for job in waiting:
        allocation = _placement(job, devices, occupied, placement)
        if allocation is not None:
            feasible.append((job, allocation))
    if not feasible:
        return None
    name = scheduler["name"]
    if name == "fifo":
        return feasible[0] if feasible[0][0] is waiting[0] else None
    if name == "gavel_greedy":
        # Handoff traverses arrival order and skips currently unavailable types.
        return feasible[0]
    if name == "tiresias_las":
        return min(feasible, key=lambda pair: (pair[0].get("attained_service", 0),
                                               pair[0]["arrival_time"], pair[0]["_order"]))
    if name == "sjf":
        def predicted(pair):
            job, allocation = pair
            candidate = _running_record(config, job, allocation, device_map)
            duration = 1 / _rates(config, running + [candidate])[-1][0]
            return duration, job["arrival_time"], job["_order"]
        return min(feasible, key=predicted)
    if name == "easy_backfill":
        head = waiting[0]
        if feasible[0][0] is head:
            return feasible[0]
        reservation = _project_head_start(config, head, running, devices, placement)
        for job, allocation in feasible:
            candidate = _running_record(config, job, allocation, device_map)
            projected = _project_head_start(config, head, running + [candidate], devices, placement)
            # Relative tolerances could permit material delay on long traces.
            # Conservatively reject every representable increase in head start.
            if projected <= reservation:
                return job, allocation
        return None
    raise ValueError(f"Unknown training scheduler: {name}")


def simulate(config, jobs, scheduler):
    """Run independent training jobs and return common metrics/event evidence."""
    if scheduler.get("name") not in NAMES:
        raise ValueError(f"Unsupported training scheduler: {scheduler.get('name')}")
    placement = "gavel_greedy" if scheduler["name"] == "gavel_greedy" else scheduler.get("placement", "pack")
    if placement not in PLACEMENTS:
        raise ValueError(f"Unsupported training placement: {placement}")
    devices = gpu_devices(config)
    device_map = {d["id"]: d for d in devices}
    copies = deepcopy(jobs)
    _validate(copies, devices, placement)
    records = []
    for index, job in enumerate(copies):
        job.setdefault("arrival_time", 0.0)
        job.setdefault("gpus", 1)
        job.setdefault("duration", 1.0)
        job.setdefault("attained_service", 0.0)
        job.setdefault("active_fraction", 1.0)
        job["_order"] = index
        job.update(start_time=None, finish_time=None, status="not_arrived", allocation=[], progress=0.0)
        records.append(job)
    pending = sorted(records, key=lambda r: (r["arrival_time"], r["_order"]))
    next_arrival = 0
    waiting, running, timeline, decisions = [], [], [], []
    now = 0.0
    horizon = config.get("simulation", {}).get("horizon")
    if horizon is not None:
        _positive(horizon, "simulation.horizon", zero=True)
    while True:
        # Completions precede arrivals at a shared timestamp.
        for record in list(running):
            if record["remaining"] == 0:
                job = record["job"]
                job.update(finish_time=now, status="completed", progress=1.0)
                decisions.append({"time": now, "event": "complete", "id": job["id"]})
                running.remove(record)
        while next_arrival < len(pending) and pending[next_arrival]["arrival_time"] <= now:
            job = pending[next_arrival]
            job["status"] = "waiting"
            waiting.append(job)
            next_arrival += 1
        if horizon is not None and now >= horizon:
            break
        while True:
            selected = _select(config, waiting, running, devices, device_map, scheduler, placement)
            if selected is None:
                break
            job, allocation = selected
            job.update(start_time=now, status="running", allocation=list(allocation))
            waiting.remove(job)
            running.append(_running_record(config, job, allocation, device_map))
            decisions.append({"time": now, "event": "start", "id": job["id"],
                              "allocation": list(allocation), "scheduler": scheduler["name"]})
        if not running and next_arrival == len(pending):
            if waiting:
                raise RuntimeError("Training scheduler made no progress despite feasible queued work")
            if horizon is not None and now < horizon:
                timeline.append({"start": now, "end": horizon, "allocated_gpus": 0,
                                 "effective_gpus": 0.0, "queue_length": 0, "memory_used_gb": 0.0,
                                 "network_wait_gpus": 0.0, "other_overhead_gpus": 0.0,
                                 "power_watts": sum(d["idle_watts"] for d in devices)})
                now = horizon
            break
        rates = _rates(config, running)
        completion_times = [now + r["remaining"] / rate[0] for r, rate in zip(running, rates)]
        finish = min(completion_times, default=math.inf)
        if finish <= now:
            # A nearly simultaneous completion can leave a positive residual
            # whose runtime is smaller than the clock's floating-point spacing.
            # Process the rounded timestamp as an event; unlike a work-fraction
            # epsilon this cannot erase a materially representable duration.
            for record, completion in zip(running, completion_times):
                if completion <= now:
                    record["remaining"] = 0.0
            continue
        arrival = pending[next_arrival]["arrival_time"] if next_arrival < len(pending) else math.inf
        end = min(finish, arrival, horizon if horizon is not None else math.inf)
        dt = end - now
        if dt <= 0 or not math.isfinite(dt):
            raise RuntimeError("Training event clock failed to advance")
        allocation_count = sum(len(r["allocation"]) for r in running)
        effective = sum(len(r["allocation"]) * r["job"]["active_fraction"] * rate[1]
                        for r, rate in zip(running, rates))
        network_wait = sum(len(r["allocation"]) * rate[2] for r, rate in zip(running, rates))
        overhead = max(0.0, allocation_count - effective - network_wait)
        occupied_devices = _occupied(running)
        timeline.append({"start": now, "end": end, "allocated_gpus": allocation_count,
                         "effective_gpus": effective, "queue_length": len(waiting),
                         "memory_used_gb": sum(len(r["allocation"]) * r["job"].get("memory_gb", 0) for r in running),
                         "network_wait_gpus": network_wait, "other_overhead_gpus": overhead,
                         "power_watts": sum(d["busy_watts"] if d["id"] in occupied_devices else d["idle_watts"]
                                            for d in devices)})
        for record, rate, completion in zip(running, rates, completion_times):
            # Only actual completion timestamps finish jobs, never a small
            # remaining fraction that could represent seconds on a long job.
            record["remaining"] = (0.0 if completion <= end else
                                   max(math.nextafter(0.0, 1.0), record["remaining"] - dt * rate[0]))
            record["job"]["progress"] = min(1.0, 1 - record["remaining"])
            record["job"]["attained_service"] += len(record["allocation"]) * dt
        now = end
    for record in records:
        record.pop("_order", None)
    network_seconds = sum((t["end"] - t["start"]) * t["network_wait_gpus"] for t in timeline)
    total_time = sum(t["end"] - t["start"] for t in timeline)
    extra = {"network_wait_gpu_seconds": network_seconds,
             "network_wait_fraction": network_seconds / (len(devices) * total_time) if total_time else 0.0,
             "placement": placement, "preemption_enabled": False}
    return {"metrics": summarize(config, records, timeline, extra), "jobs": records,
            "timeline": timeline, "decisions": decisions}
