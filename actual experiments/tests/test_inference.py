"""Analytical GPU accounting and request-level inference scheduling checks."""
import copy
import json
import math
import unittest

from gpu_experiments.inference import simulate
from gpu_experiments.inference_policies import rad_toy, slai_toy


def config(gpus=1, horizon=None, **model):
    return {
        "cluster": {
            "nodes": [{"id": "n0", "gpus": gpus, "memory_gb": 16, "speed": 1,
                       "idle_watts": 10, "busy_watts": 100}],
            "cooling": {"pue": 1, "compute_factor": 1},
        },
        "simulation": {"horizon": horizon, "target_utilization": .7},
        "model": {"model_memory_gb": 4, "prefill_tokens_per_second": 10,
                  "decode_tokens_per_second": 2, "batch_overhead": 1,
                  "max_batch_size": 2, "prefill_active_fraction": .8,
                  "decode_active_fraction": .4, "slack_threshold": .02, **model},
    }


def request(identity="a", arrival=0, prompt=20, output=2, memory=2, ttft=20, tbt=10):
    return {"id": identity, "arrival_time": arrival, "prompt_tokens": prompt,
            "output_tokens": output, "memory_gb": memory, "ttft_slo": ttft, "tbt_slo": tbt}


class InferencePolicyTests(unittest.TestCase):
    def test_rad_cost_function_changes_choice(self):
        prefills = [{"id": "p"}]
        decodes = [{"id": "d"}]
        self.assertEqual(rad_toy(prefills, decodes, 1, lambda _: 2, lambda _: 1), ("decode", ["d"]))
        self.assertEqual(rad_toy(prefills, decodes, 1, lambda _: .5, lambda _: 1), ("prefill", ["p"]))

    def test_rad_never_exceeds_limit_and_validates_costs(self):
        prefills = [{"id": str(i)} for i in range(10)]
        self.assertEqual(len(rad_toy(prefills, [], 3, lambda _: 1, lambda _: 1)[1]), 3)
        with self.assertRaises(ValueError):
            rad_toy(prefills, [], 3, lambda _: float("nan"), lambda _: 1)
        with self.assertRaises(ValueError):
            rad_toy(prefills, [], 0, lambda _: 1, lambda _: 1)

    def test_slai_handoff_urgency_and_shortest_prompt(self):
        prefills = [{"id": "long", "prompt_tokens": 100}, {"id": "short", "prompt_tokens": 10}]
        decodes = [{"id": "d", "next_token_deadline": 1}]
        before = copy.deepcopy((prefills, decodes))
        self.assertEqual(slai_toy(prefills, decodes, .99, 1), ("decode", ["d"]))
        self.assertEqual(slai_toy(prefills, decodes, 0, 1), ("prefill", ["short"]))
        self.assertEqual((prefills, decodes), before)

    def test_slai_lookahead_prevents_delaying_decode_with_prefill(self):
        prefills = [{"id": "p", "prompt_tokens": 10}]
        decodes = [{"id": "d", "next_token_deadline": 2}]
        self.assertEqual(slai_toy(prefills, decodes, 0, 1), ("prefill", ["p"]))
        self.assertEqual(slai_toy(prefills, decodes, 0, 1, prefill_cost=lambda _: 2,
                                  decode_cost=lambda _: 1), ("decode", ["d"]))


class InferenceEngineTests(unittest.TestCase):
    def test_analytic_single_request_and_true_first_output(self):
        result = simulate(config(), [request()], {"name": "rad"})
        metrics, row = result["metrics"], result["jobs"][0]
        # Prefill: overhead 1 + compute 2; each decode: overhead 1 + compute .5.
        self.assertEqual(row["prefill_finish_time"], 3)
        self.assertEqual(row["first_token_time"], 4.5)
        self.assertEqual(row["finish_time"], 6)
        self.assertEqual(row["ttft_seconds"], 4.5)
        self.assertAlmostEqual(metrics["effective_gpu_seconds"], 2*.8 + 2*.5*.4)
        self.assertEqual(metrics["utilization"], 1)
        self.assertAlmostEqual(metrics["effective_utilization"], 1/3)
        self.assertEqual([t["time"] for t in result["tokens"]], [4.5, 6])
        self.assertEqual(metrics["output_token_throughput_per_second"], 2/6)

    def test_mid_overhead_horizon_does_not_credit_compute_or_tokens(self):
        result = simulate(config(horizon=.5), [request()], {"name": "rad"})
        self.assertEqual(result["metrics"]["effective_gpu_seconds"], 0)
        self.assertEqual(result["metrics"]["allocated_gpu_seconds"], .5)
        self.assertEqual(result["metrics"]["output_tokens_generated"], 0)
        self.assertFalse(result["batches"][0]["completed"])
        self.assertEqual(result["batches"][0]["end_time"], .5)
        self.assertEqual(result["jobs"][0]["status"], "running")

    def test_mid_compute_horizon_credits_only_elapsed_compute(self):
        result = simulate(config(horizon=2), [request()], {"name": "rad"})
        self.assertAlmostEqual(result["metrics"]["effective_gpu_seconds"], .8)
        self.assertEqual(result["metrics"]["output_tokens_generated"], 0)
        self.assertIsNone(result["jobs"][0]["prefill_finish_time"])

    def test_completion_at_horizon_and_idle_tail(self):
        at = simulate(config(horizon=6), [request()], {"name": "rad"})
        self.assertEqual(at["jobs"][0]["status"], "completed")
        self.assertEqual(at["metrics"]["output_tokens_generated"], 2)
        tail = simulate(config(horizon=10), [request()], {"name": "rad"})
        self.assertEqual(tail["timeline"][-1]["allocated_gpus"], 0)
        self.assertAlmostEqual(tail["metrics"]["utilization"], .6)
        self.assertAlmostEqual(tail["metrics"]["effective_utilization"], .2)

    def test_completion_just_beyond_horizon_stays_incomplete(self):
        cutoff = math.nextafter(6.0, 0)
        result = simulate(config(horizon=cutoff), [request()], {"name": "rad"})
        self.assertEqual(result["jobs"][0]["status"], "running")
        self.assertEqual(result["metrics"]["output_tokens_generated"], 1)
        self.assertEqual(result["timeline"][-1]["end"], cutoff)
        self.assertFalse(result["batches"][-1]["completed"])

    def test_multiple_replicas_reserve_and_release_memory(self):
        jobs = [request(str(i), memory=8, output=1) for i in range(5)]
        for policy in ("fifo", "rad", "slai"):
            result = simulate(config(gpus=2), jobs, {"name": policy})
            self.assertEqual(result["metrics"]["completed_jobs"], 5)
            self.assertTrue(all(i["max_device_memory_gb"] <= 16 for i in result["timeline"]))
            self.assertEqual(len({r["gpu_id"] for r in result["jobs"]}), 2)
            self.assertTrue(all(0 <= t["effective_gpus"] <= t["allocated_gpus"] <= 2 for t in result["timeline"]))
            for row in result["jobs"]:
                self.assertLess(row["prefill_finish_time"], row["first_token_time"])
                self.assertEqual(row["generated_tokens"], 1)

    def test_slai_orders_before_memory_filter(self):
        jobs = [request("long", prompt=100, memory=10, output=1),
                request("short", prompt=10, memory=10, output=1)]
        result = simulate(config(), jobs, {"name": "slai"})
        self.assertEqual(result["batches"][0]["request_ids"], ["short"])

    def test_unfinished_slo_failures_are_not_hidden(self):
        result = simulate(config(horizon=2), [request(ttft=.5)], {"name": "slai"})
        self.assertEqual(result["metrics"]["ttft_observed_requests"], 0)
        self.assertEqual(result["metrics"]["ttft_slo_missed_requests"], 1)
        self.assertEqual(result["metrics"]["ttft_slo_miss_fraction"], 1)
        self.assertEqual(result["metrics"]["request_slo_failures"], 1)

    def test_overdue_pending_tbt_is_separate_from_observed_intervals(self):
        result = simulate(config(horizon=5.5), [request(ttft=10, tbt=.1)], {"name": "slai"})
        self.assertEqual(result["metrics"]["output_tokens_generated"], 1)
        self.assertEqual(result["metrics"]["inter_token_intervals_observed"], 0)
        self.assertIsNone(result["metrics"]["inter_token_slo_miss_fraction"])
        self.assertEqual(result["metrics"]["overdue_pending_inter_token_intervals"], 1)

    def test_future_jobs_visible_and_no_post_cutoff_start(self):
        future = math.nextafter(1.0, math.inf)
        result = simulate(config(horizon=1), [request("now", arrival=1), request("future", arrival=future)], {"name": "rad"})
        self.assertEqual([r["status"] for r in result["jobs"]], ["waiting", "not_arrived"])
        self.assertFalse(result["batches"])
        self.assertEqual(result["metrics"]["arrived_jobs"], 1)

    def test_reproducible_pure_inputs_and_finite_json(self):
        jobs = [request("a"), request("b", arrival=.5, prompt=50, output=3)]
        cfg = config(gpus=2)
        before = copy.deepcopy((cfg, jobs))
        result = simulate(cfg, jobs, {"name": "rad"})
        self.assertEqual(result, simulate(cfg, jobs, {"name": "rad"}))
        self.assertEqual(before, (cfg, jobs))
        json.dumps(result, allow_nan=False)

    def test_invalid_and_impossible_future_requests_rejected(self):
        with self.assertRaisesRegex(ValueError, "cannot fit"):
            simulate(config(horizon=1), [request(arrival=100, memory=13)], {"name": "rad"})
        with self.assertRaisesRegex(ValueError, "output_tokens"):
            simulate(config(), [request(output=0)], {"name": "rad"})
        with self.assertRaisesRegex(ValueError, "unique"):
            simulate(config(), [request(), request()], {"name": "rad"})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            simulate(config(), [], {"name": "gavel_greedy"})

    def test_empty_workload_and_zero_horizon(self):
        empty = simulate(config(horizon=2), [], {"name": "slai"})
        self.assertEqual(empty["metrics"]["utilization"], 0)
        self.assertEqual(empty["timeline"][-1]["end"], 2)
        zero = simulate(config(horizon=0), [request()], {"name": "rad"})
        self.assertEqual(zero["jobs"][0]["status"], "waiting")
        self.assertEqual(zero["metrics"]["completed_jobs"], 0)


if __name__ == "__main__":
    unittest.main()
