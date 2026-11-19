"""Pure batch choices implementing the handoff's simplified policy contracts.

These functions are research-inspired approximations, not reproductions of the
RAD or SLAI papers. The adapter orders memory-feasible candidates and provides
the same deterministic cost model to each policy.
"""
from __future__ import annotations

import math


def _cost(callback, batch):
    value = float(callback(batch))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("A batch cost must be finite and strictly positive")
    return value


def _batch_limit(value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("max_batch_size must be a positive integer")


def rad_toy(prefill_jobs, decode_jobs, max_batch_size, prefill_cost, decode_cost):
    """Maximize request phase-steps/second over ordered queue prefixes.

    Prefill and one-token decode each count as one request step. This objective
    is not output-token throughput. Ties prefer decode, then larger batches.
    """
    _batch_limit(max_batch_size)
    best = None
    for phase, queue, callback in (("prefill", prefill_jobs, prefill_cost),
                                   ("decode", decode_jobs, decode_cost)):
        for size in range(1, min(max_batch_size, len(queue)) + 1):
            batch = queue[:size]
            score = (size / _cost(callback, batch), phase == "decode", size)
            if best is None or score > best[0]:
                best = (score, phase, [item["id"] for item in batch])
    return (None, []) if best is None else (best[1], best[2])


def slai_toy(prefill_jobs, decode_jobs, now, max_batch_size, slack_threshold=0.02,
             *, prefill_cost=None, decode_cost=None):
    """EDF decodes and shortest-prefill-first, optionally using cost lookahead.

    With no callbacks, urgency is exactly the handoff's now+slack rule. With
    callbacks, choose decode when its predicted completion is urgent or when
    the available prefill followed by decode would overrun the earliest token
    deadline. This local heuristic cannot guarantee SLO feasibility.
    """
    _batch_limit(max_batch_size)
    if not math.isfinite(now) or not math.isfinite(slack_threshold) or slack_threshold < 0:
        raise ValueError("now and slack_threshold must be finite; slack must be nonnegative")
    prefills = sorted(prefill_jobs, key=lambda j: (j["prompt_tokens"], j.get("arrival_time", 0), j["id"]))[:max_batch_size]
    decodes = sorted(decode_jobs, key=lambda j: (j["next_token_deadline"], j.get("arrival_time", 0), j["id"]))[:max_batch_size]
    if decodes:
        earliest = decodes[0]["next_token_deadline"]
        decode_duration = _cost(decode_cost, decodes) if decode_cost else 0.0
        urgent = earliest <= now + slack_threshold + decode_duration
        if prefills and prefill_cost and decode_cost:
            urgent = urgent or earliest < now + _cost(prefill_cost, prefills) + decode_duration
        if urgent or not prefills:
            return "decode", [j["id"] for j in decodes]
    if prefills:
        return "prefill", [j["id"] for j in prefills]
    return None, []


def fifo_batch(prefill_jobs, decode_jobs, max_batch_size):
    """Batch the feasible phase whose oldest request arrived first; decode ties."""
    _batch_limit(max_batch_size)
    prefills = sorted(prefill_jobs, key=lambda j: (j["arrival_time"], j["id"]))
    decodes = sorted(decode_jobs, key=lambda j: (j["arrival_time"], j["id"]))
    if decodes and (not prefills or decodes[0]["arrival_time"] <= prefills[0]["arrival_time"]):
        return "decode", [j["id"] for j in decodes[:max_batch_size]]
    if prefills:
        return "prefill", [j["id"] for j in prefills[:max_batch_size]]
    return None, []
