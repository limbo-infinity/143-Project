"""Pure, research-inspired batch choices; these are not paper reproductions.

Memory filtering belongs to the adapter and must respect each policy's ordering.
The simulator supplies deterministic cost callbacks shared by all policies.
"""

from __future__ import annotations

import math


def _cost(callback, batch):
    value = float(callback(batch))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("A batch cost must be finite and strictly positive")
    return value


def rad_toy(prefill_jobs, decode_jobs, max_batch_size, prefill_cost, decode_cost):
    """Maximize request phase-steps per second over ordered queue prefixes.

    A prefill step and a one-token decode step each count as one request step.
    This objective is deliberately not called output-token throughput. Equal
    scores favor decode, then the larger batch, for deterministic decisions.
    """
    if not isinstance(max_batch_size, int) or isinstance(max_batch_size, bool) or max_batch_size < 1:
        raise ValueError("max_batch_size must be a positive integer")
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
    """EDF decodes and shortest-prefill-first with optional cost lookahead.

    Without callbacks this retains the handoff's current-time urgency rule.
    With both callbacks it also avoids an available prefill when that batch
    followed by the next decode batch would exceed the earliest token deadline.
    This local estimate cannot promise feasibility under an overloaded stream.
    """
    if not isinstance(max_batch_size, int) or isinstance(max_batch_size, bool) or max_batch_size < 1:
        raise ValueError("max_batch_size must be a positive integer")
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
    """Batch the phase whose oldest request arrived first; ties favor decode."""
    prefills = sorted(prefill_jobs, key=lambda j: (j["arrival_time"], j["id"]))
    decodes = sorted(decode_jobs, key=lambda j: (j["arrival_time"], j["id"]))
    if decodes and (not prefills or decodes[0]["arrival_time"] <= prefills[0]["arrival_time"]):
        return "decode", [j["id"] for j in decodes[:max_batch_size]]
    if prefills:
        return "prefill", [j["id"] for j in prefills[:max_batch_size]]
    return None, []
