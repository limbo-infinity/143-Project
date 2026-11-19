"""Event-driven prefill/decode batches on independent GPU model replicas.

Requests stay on one GPU from prefill through completion; a conservative fixed
KV budget plus model weights occupies memory. Only active batch execution counts
as GPU allocation. Batch overhead precedes productive compute. The first output
token is emitted at the first decode completion, intentionally unlike systems
that emit it at prefill completion. All compared policies share this convention.

The model is synthetic: phase costs are token counts divided by configurable
rates, with per-batch launch overhead and per-phase useful-compute fractions.
"""
from __future__ import annotations

from copy import deepcopy
import math
from statistics import mean, median

from .common import gpu_devices, summarize
from .inference_policies import fifo_batch, rad_toy, slai_toy


EPS = 1e-10  # Memory and deadline comparison tolerance, not an event-time cutoff.


def _percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * q
    low = int(index)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (index - low)


def _finite(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{label} must be {'positive' if positive else 'nonnegative'}")


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def simulate(config, jobs, scheduler):
    """Return metrics, request rows, event intervals, batch decisions and tokens."""
    policy = scheduler["name"]
    if policy not in {"fifo", "rad", "slai"}:
        raise ValueError(f"Unsupported inference scheduler: {policy}")
    devices = gpu_devices(config)
    if not devices:
        raise ValueError("Inference requires at least one GPU")
    model = dict(config.get("model", {}))
    defaults = {
        "prefill_tokens_per_second": 10000.0, "decode_tokens_per_second": 200.0,
        "batch_overhead": 0.001, "max_batch_size": 8,
        "prefill_active_fraction": 0.9, "decode_active_fraction": 0.35,
        "model_memory_gb": 16.0, "slack_threshold": 0.02,
    }
    for name, value in defaults.items():
        model.setdefault(name, value)
    for name in ("prefill_tokens_per_second", "decode_tokens_per_second"):
        _finite(model[name], name, positive=True)
    for name in ("batch_overhead", "model_memory_gb", "slack_threshold"):
        _finite(model[name], name)
    for name in ("prefill_active_fraction", "decode_active_fraction"):
        _finite(model[name], name)
        if model[name] > 1:
            raise ValueError(f"{name} cannot exceed one")
    _integer(model["max_batch_size"], "max_batch_size")
    compute_factor = config["cluster"].get("cooling", {}).get("compute_factor", 1.0)
    _finite(compute_factor, "compute_factor", positive=True)
    horizon = config.get("simulation", {}).get("horizon")
    if horizon is not None:
        _finite(horizon, "horizon")
    replicas = []
    for device in devices:
        _finite(device["speed"], "GPU speed", positive=True)
        if device["memory_gb"] < model["model_memory_gb"]:
            raise ValueError(f"Model weights exceed GPU {device['id']} memory")
        replicas.append({"device": device, "residents": set(), "batch": None})

    states = {}
    ordered = []
    for original in jobs:
        job = deepcopy(original)
        identity = job.get("id")
        if not isinstance(identity, str) or not identity or identity in states:
            raise ValueError("Inference request IDs must be unique nonempty strings")
        for name in ("arrival_time", "memory_gb"):
            _finite(job[name], f"{identity}.{name}")
        for name in ("ttft_slo", "tbt_slo"):
            _finite(job[name], f"{identity}.{name}", positive=True)
        _integer(job["prompt_tokens"], f"{identity}.prompt_tokens")
        _integer(job["output_tokens"], f"{identity}.output_tokens")
        if not any(job["memory_gb"] + model["model_memory_gb"] <= d["memory_gb"] + EPS for d in devices):
            raise ValueError(f"Request {identity} cannot fit model plus KV memory on any GPU")
        state = {
            **job, "stage": "waiting", "gpu_id": None, "start_time": None,
            "prefill_finish_time": None, "first_token_time": None,
            "finish_time": None, "generated_tokens": 0,
            "next_token_deadline": job["arrival_time"] + job["ttft_slo"],
            "last_token_time": None, "token_slo_misses": 0,
            "tbt_slo_misses": 0, "token_times": [],
        }
        states[identity] = state
        ordered.append(state)
    arrivals = sorted(ordered, key=lambda j: (j["arrival_time"], j["id"]))
    arrival_index = 0
    now = 0.0
    timeline, batches, tokens = [], [], []

    def resident_memory(replica):
        return model["model_memory_gb"] + sum(states[i]["memory_gb"] for i in replica["residents"])

    def durations(replica, phase, batch):
        speed = replica["device"]["speed"] * compute_factor
        if phase == "prefill":
            compute = sum(j["prompt_tokens"] for j in batch) / (model["prefill_tokens_per_second"] * speed)
        else:
            compute = len(batch) / (model["decode_tokens_per_second"] * speed)
        return model["batch_overhead"], compute

    def complete_batches():
        for replica in replicas:
            batch = replica["batch"]
            # Do not complete a batch just beyond a fixed horizon through an
            # epsilon comparison. Event times are chosen from these exact values.
            if batch is None or batch["scheduled_finish_time"] > now:
                continue
            batch["completed"] = True
            batch["end_time"] = now
            batch["elapsed_seconds"] = now - batch["start_time"]
            for identity in batch["request_ids"]:
                state = states[identity]
                if batch["phase"] == "prefill":
                    state["stage"] = "decode"
                    state["prefill_finish_time"] = now
                else:
                    index = state["generated_tokens"] + 1
                    deadline = state["next_token_deadline"]
                    missed = now > deadline + EPS
                    interval = None if state["last_token_time"] is None else now - state["last_token_time"]
                    state["generated_tokens"] = index
                    state["token_slo_misses"] += int(missed)
                    state["tbt_slo_misses"] += int(missed and index > 1)
                    state["token_times"].append(now)
                    if index == 1:
                        state["first_token_time"] = now
                    state["last_token_time"] = now
                    state["next_token_deadline"] = now + state["tbt_slo"]
                    tokens.append({
                        "id": identity, "gpu_id": state["gpu_id"], "token_index": index,
                        "time": now, "deadline": deadline, "deadline_missed": missed,
                        "inter_token_seconds": interval,
                    })
                    if index == state["output_tokens"]:
                        state["stage"] = "completed"
                        state["finish_time"] = now
                        replica["residents"].remove(identity)
                    else:
                        state["stage"] = "decode"
            if batch["phase"] == "decode":
                batch["output_tokens_emitted"] = len(batch["request_ids"])
            replica["batch"] = None

    def start_batches():
        for replica in replicas:
            if replica["batch"] is not None:
                continue
            waiting = [j for j in ordered if j["stage"] == "waiting" and j["arrival_time"] <= now]
            if policy == "slai":
                waiting.sort(key=lambda j: (j["prompt_tokens"], j["arrival_time"], j["id"]))
            else:
                waiting.sort(key=lambda j: (j["arrival_time"], j["id"]))
            free_memory = replica["device"]["memory_gb"] - resident_memory(replica)
            prefills = []
            # Filter after the policy's ordering; arrival-first memory filtering
            # would otherwise hide short prompts from SLAI's priority rule.
            for state in waiting:
                if state["memory_gb"] <= free_memory + EPS:
                    prefills.append(state)
                    free_memory -= state["memory_gb"]
                    if len(prefills) == model["max_batch_size"]:
                        break
            decodes = [states[i] for i in replica["residents"] if states[i]["stage"] == "decode"]
            decodes.sort(key=lambda j: (j["arrival_time"], j["id"]))
            prefill_cost = lambda batch: sum(durations(replica, "prefill", batch))
            decode_cost = lambda batch: sum(durations(replica, "decode", batch))
            if policy == "rad":
                phase, identities = rad_toy(prefills, decodes, model["max_batch_size"], prefill_cost, decode_cost)
            elif policy == "slai":
                phase, identities = slai_toy(prefills, decodes, now, model["max_batch_size"], model["slack_threshold"],
                                              prefill_cost=prefill_cost, decode_cost=decode_cost)
            else:
                phase, identities = fifo_batch(prefills, decodes, model["max_batch_size"])
            if not identities:
                continue
            eligible = {j["id"] for j in (prefills if phase == "prefill" else decodes)}
            if phase not in {"prefill", "decode"} or len(set(identities)) != len(identities) or not set(identities) <= eligible:
                raise RuntimeError("Inference policy returned an invalid batch")
            if len(identities) > model["max_batch_size"]:
                raise RuntimeError("Inference policy exceeded max_batch_size")
            selected = [states[i] for i in identities]
            if phase == "prefill":
                if resident_memory(replica) + sum(s["memory_gb"] for s in selected) > replica["device"]["memory_gb"] + EPS:
                    raise RuntimeError("Inference policy exceeded GPU memory")
                for state in selected:
                    state["start_time"] = now
                    state["gpu_id"] = replica["device"]["id"]
                    replica["residents"].add(state["id"])
            for state in selected:
                state["stage"] = phase + "_running"
            overhead, compute = durations(replica, phase, selected)
            finish = now + overhead + compute
            if not math.isfinite(finish) or finish <= now:
                raise ValueError("Batch runtime is not representable at this simulation clock")
            batch = {
                "batch_id": len(batches), "gpu_id": replica["device"]["id"],
                "phase": phase, "request_ids": list(identities), "batch_size": len(identities),
                "start_time": now, "compute_start_time": now + overhead,
                "scheduled_finish_time": finish, "end_time": None,
                "elapsed_seconds": 0.0, "compute_seconds": compute,
                "overhead_seconds": overhead, "completed": False,
                "prompt_tokens": sum(s["prompt_tokens"] for s in selected) if phase == "prefill" else 0,
                "output_tokens_emitted": 0,
            }
            replica["batch"] = batch
            batches.append(batch)

    while True:
        complete_batches()
        while arrival_index < len(arrivals) and arrivals[arrival_index]["arrival_time"] <= now:
            arrival_index += 1
        if horizon is not None and now >= horizon:
            break
        if horizon is None and all(j["stage"] == "completed" for j in ordered):
            break
        start_batches()
        events = []
        if arrival_index < len(arrivals):
            events.append(arrivals[arrival_index]["arrival_time"])
        for replica in replicas:
            batch = replica["batch"]
            if batch:
                events.append(batch["scheduled_finish_time"])
                if batch["compute_start_time"] > now:
                    events.append(batch["compute_start_time"])
        if horizon is not None:
            events.append(horizon)
        if not events:
            raise RuntimeError("Inference is stalled despite individually feasible requests")
        next_time = min(event for event in events if event > now)
        allocated = sum(replica["batch"] is not None for replica in replicas)
        effective = sum(
            model[replica["batch"]["phase"] + "_active_fraction"]
            for replica in replicas
            if replica["batch"] is not None and replica["batch"]["compute_start_time"] <= now
        )
        power = sum(replica["device"]["busy_watts"] if replica["batch"] else replica["device"]["idle_watts"]
                    for replica in replicas)
        timeline.append({
            "start": now, "end": next_time, "allocated_gpus": allocated,
            "effective_gpus": effective,
            "queue_length": sum(j["arrival_time"] <= now and j["stage"] in {"waiting", "decode"} for j in ordered),
            "memory_used_gb": sum(resident_memory(replica) for replica in replicas),
            "max_device_memory_gb": max(resident_memory(replica) for replica in replicas),
            "network_wait_gpus": 0.0, "other_overhead_gpus": allocated - effective,
            "power_watts": power,
        })
        now = next_time

    for replica in replicas:
        batch = replica["batch"]
        if batch:
            batch["end_time"] = now
            batch["elapsed_seconds"] = now - batch["start_time"]
    rows = []
    for state in ordered:
        if state["finish_time"] is not None:
            status = "completed"
        elif state["arrival_time"] > now:
            status = "not_arrived"
        elif state["start_time"] is None:
            status = "waiting"
        else:
            status = "running"
        rows.append({
            **state, "status": status,
            "ttft_seconds": None if state["first_token_time"] is None else state["first_token_time"] - state["arrival_time"],
            "pending_token_deadline_missed": status in {"running", "waiting"} and state["next_token_deadline"] < now - EPS,
        })
    ttfts = [r["ttft_seconds"] for r in rows if r["ttft_seconds"] is not None]
    tbt_intervals = [token["inter_token_seconds"] for token in tokens if token["token_index"] > 1]
    first_late = sum(r["ttft_seconds"] is not None and r["ttft_seconds"] > r["ttft_slo"] + EPS for r in rows)
    overdue_first = sum(r["first_token_time"] is None and r["arrival_time"] <= now and r["arrival_time"] + r["ttft_slo"] < now - EPS for r in rows)
    overdue_next = sum(r["generated_tokens"] > 0 and r["status"] == "running" and r["pending_token_deadline_missed"] for r in rows)
    tbt_misses = sum(r["tbt_slo_misses"] for r in rows)
    ttft_resolved = len(ttfts) + overdue_first
    known_slo_failures = sum(r["token_slo_misses"] > 0 or r["pending_token_deadline_missed"] for r in rows)
    completed_successes = sum(r["status"] == "completed" and r["token_slo_misses"] == 0 for r in rows)
    resolved_requests = known_slo_failures + completed_successes
    extra = {
        "output_tokens_generated": len(tokens),
        "output_token_throughput_per_second": len(tokens) / now if now else 0.0,
        "mean_ttft_seconds": mean(ttfts) if ttfts else None,
        "median_ttft_seconds": median(ttfts) if ttfts else None,
        "p95_ttft_seconds": _percentile(ttfts, 0.95),
        "ttft_observed_requests": len(ttfts),
        "ttft_slo_resolved_requests": ttft_resolved,
        "ttft_slo_missed_requests": first_late + overdue_first,
        "ttft_slo_miss_fraction": (first_late + overdue_first) / ttft_resolved if ttft_resolved else None,
        "ttft_unresolved_requests": sum(r["arrival_time"] <= now and r["first_token_time"] is None for r in rows) - overdue_first,
        "mean_inter_token_seconds": mean(tbt_intervals) if tbt_intervals else None,
        "p95_inter_token_seconds": _percentile(tbt_intervals, .95),
        "inter_token_intervals_observed": len(tbt_intervals),
        "inter_token_slo_misses": tbt_misses,
        "inter_token_slo_miss_fraction": tbt_misses / len(tbt_intervals) if tbt_intervals else None,
        "overdue_pending_inter_token_intervals": overdue_next,
        "token_deadline_misses": sum(t["deadline_missed"] for t in tokens),
        "token_deadline_miss_fraction": sum(t["deadline_missed"] for t in tokens) / len(tokens) if tokens else None,
        "request_slo_failures": known_slo_failures,
        "request_slo_resolved_requests": resolved_requests,
        "request_slo_miss_fraction": known_slo_failures / resolved_requests if resolved_requests else None,
        "batches_started": len(batches), "batches_completed": sum(b["completed"] for b in batches),
        "mean_batch_size": mean(b["batch_size"] for b in batches) if batches else None,
        "peak_device_memory_gb": max((r["max_device_memory_gb"] for r in timeline), default=model["model_memory_gb"]),
    }
    return {"metrics": summarize(config, rows, timeline, extra), "jobs": rows,
            "timeline": timeline, "batches": batches, "tokens": tokens}
