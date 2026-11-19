import copy
import unittest

from gpu_experiments.training import simulate


def config(gpus=4, horizon=None, nodes=None, bandwidth=100):
    return {"mode": "training", "cluster": {
        "nodes": nodes or [{"id": "n0", "type": "A100", "gpus": gpus, "memory_gb": 80,
                            "speed": 1, "idle_watts": 50, "busy_watts": 300}],
        "network": {"inter_node_gbps": bandwidth, "intra_node_gbps": 600, "latency_us": 0, "contention": True},
        "cooling": {"pue": 1, "compute_factor": 1}},
        "simulation": {"horizon": horizon, "target_utilization": .7}}


def job(jid, arrival, duration, gpus=1, **kwargs):
    return dict(id=jid, arrival_time=arrival, duration=duration, gpus=gpus,
                active_fraction=kwargs.pop("active_fraction", 1), memory_gb=1,
                communication_gb=kwargs.pop("communication_gb", 0), collective_steps=0,
                attained_service=kwargs.pop("attained_service", 0), **kwargs)


def rows(result):
    return {r["id"]: r for r in result["jobs"]}


class TrainingTests(unittest.TestCase):
    def test_exact_fifo_and_backfill_schedule(self):
        jobs = [job("a", 0, 10, 2), job("b", 1, 4, 4), job("c", 2, 2, 2)]
        fifo = simulate(config(), jobs, {"name": "fifo"})
        backfill = simulate(config(), jobs, {"name": "easy_backfill"})
        self.assertEqual(rows(fifo)["c"]["finish_time"], 16)
        self.assertEqual(rows(backfill)["c"]["start_time"], 2)
        self.assertEqual(rows(backfill)["b"]["start_time"], 10)
        self.assertAlmostEqual(fifo["metrics"]["utilization"], 40 / 64)
        self.assertAlmostEqual(backfill["metrics"]["effective_utilization"], 40 / 56)

    def test_requested_gpu_count_does_not_divide_duration(self):
        result = simulate(config(gpus=8), [job("large", 0, 7200, 8)], {"name": "fifo"})
        self.assertEqual(result["jobs"][0]["finish_time"], 7200)
        self.assertEqual(result["jobs"][0]["attained_service"], 57600)

    def test_effective_is_compute_active_fraction_not_allocation(self):
        result = simulate(config(gpus=2), [job("a", 2, 10, 2, active_fraction=.4)], {"name": "fifo"})
        self.assertAlmostEqual(result["metrics"]["utilization"], 10 / 12)
        self.assertAlmostEqual(result["metrics"]["effective_utilization"], 4 / 12)

    def test_sjf_runs_shortest_fitting_job_and_stable_ties(self):
        jobs = [job("large", 0, 10, 4), job("small", 0, 2, 2), job("tie", 0, 2, 2)]
        result = simulate(config(), jobs, {"name": "sjf"})
        starts = [d["id"] for d in result["decisions"] if d["event"] == "start"]
        self.assertEqual(starts, ["small", "tie", "large"])

    def test_backfill_rejects_candidate_that_delays_head(self):
        jobs = [job("a", 0, 10, 2), job("b", 1, 2, 4), job("c", 2, 20, 2)]
        result = simulate(config(), jobs, {"name": "easy_backfill"})
        self.assertEqual(rows(result)["b"]["start_time"], 10)
        self.assertEqual(rows(result)["c"]["start_time"], 12)

    def test_las_admission_uses_prior_attained_service(self):
        result = simulate(config(gpus=1), [job("old", 0, 10, attained_service=50),
                                          job("fresh", 0, 1)], {"name": "tiresias_las"})
        self.assertEqual(rows(result)["fresh"]["start_time"], 0)
        self.assertEqual(rows(result)["old"]["start_time"], 1)
        self.assertFalse(result["metrics"]["preemption_enabled"])

    def test_las_does_not_preempt(self):
        result = simulate(config(gpus=1), [job("old", 0, 10), job("new", 1, 1)], {"name": "tiresias_las"})
        self.assertEqual(rows(result)["new"]["start_time"], 10)

    def test_gavel_and_pack_share_same_throughput_execution_model(self):
        nodes = [{"id": "n0", "type": "V100", "gpus": 1, "memory_gb": 32, "speed": 1,
                  "idle_watts": 50, "busy_watts": 300},
                 {"id": "n1", "type": "A100", "gpus": 1, "memory_gb": 80, "speed": 2,
                  "idle_watts": 50, "busy_watts": 300}]
        jobs = [job("a", 0, 99, throughput={"V100": 2, "A100": 10}, work=20)]
        baseline = simulate(config(nodes=nodes), jobs, {"name": "fifo"})
        gavel = simulate(config(nodes=nodes), jobs, {"name": "gavel_greedy"})
        self.assertEqual(rows(baseline)["a"]["finish_time"], 10)
        self.assertEqual(rows(gavel)["a"]["finish_time"], 2)
        self.assertNotEqual(rows(baseline)["a"]["allocation"], rows(gavel)["a"]["allocation"])

    def test_gavel_rejects_multigpu_profile(self):
        with self.assertRaisesRegex(ValueError, "one GPU"):
            simulate(config(), [job("bad", 0, 1, 2, throughput={"A100": 3}, work=1)], {"name": "gavel_greedy"})

    def test_network_cost_and_time_conservation(self):
        nodes = [{"id": str(n), "type": "A100", "gpus": 1, "memory_gb": 80, "speed": 1,
                  "idle_watts": 50, "busy_watts": 300} for n in range(2)]
        result = simulate(config(nodes=nodes, bandwidth=8),
                          [job("a", 0, 10, 2, communication_gb=10, active_fraction=.5)], {"name": "fifo"})
        self.assertEqual(rows(result)["a"]["finish_time"], 20)
        self.assertAlmostEqual(result["metrics"]["effective_utilization"], .25)
        self.assertAlmostEqual(result["metrics"]["network_wait_fraction"], .5)
        for interval in result["timeline"]:
            self.assertAlmostEqual(interval["allocated_gpus"], interval["effective_gpus"] +
                                   interval["network_wait_gpus"] + interval["other_overhead_gpus"])

    def test_shared_network_recomputed_after_completion(self):
        nodes = [{"id": str(n), "type": "A100", "gpus": 1, "memory_gb": 80, "speed": 1,
                  "idle_watts": 50, "busy_watts": 300} for n in range(4)]
        result = simulate(config(nodes=nodes, bandwidth=8),
                          [job("a", 0, 10, 2, communication_gb=10),
                           job("b", 0, 5, 2, communication_gb=5)], {"name": "fifo"})
        self.assertAlmostEqual(rows(result)["b"]["finish_time"], 15)
        self.assertAlmostEqual(rows(result)["a"]["finish_time"], 25)

    def test_backfill_protects_head_from_network_contention(self):
        nodes = [{"id": str(n), "type": "A100", "gpus": 1, "memory_gb": 80, "speed": 1,
                  "idle_watts": 50, "busy_watts": 300} for n in range(4)]
        jobs = [job("running", 0, 10, 2, communication_gb=10), job("head", 1, 2, 4),
                job("candidate", 2, 1, 2, communication_gb=1)]
        result = simulate(config(nodes=nodes, bandwidth=8), jobs, {"name": "easy_backfill"})
        self.assertAlmostEqual(rows(result)["head"]["start_time"], 20)
        self.assertAlmostEqual(rows(result)["candidate"]["start_time"], 22)

    def test_horizon_completion_at_cutoff_and_idle_tail(self):
        result = simulate(config(gpus=1, horizon=10), [job("a", 0, 10), job("b", 10, 1)], {"name": "fifo"})
        self.assertEqual(rows(result)["a"]["status"], "completed")
        self.assertEqual(rows(result)["b"]["status"], "waiting")
        self.assertIsNone(rows(result)["b"]["start_time"])
        tail = simulate(config(gpus=1, horizon=20), [job("a", 0, 10)], {"name": "fifo"})
        self.assertAlmostEqual(tail["metrics"]["utilization"], .5)
        self.assertEqual(tail["timeline"][-1]["end"], 20)

    def test_horizon_keeps_running_waiting_and_future_jobs(self):
        jobs = [job("running", 0, 10), job("waiting", 1, 1), job("future", 20, 1)]
        result = simulate(config(gpus=1, horizon=5), jobs, {"name": "fifo"})
        self.assertEqual([r["status"] for r in result["jobs"]], ["running", "waiting", "not_arrived"])
        self.assertAlmostEqual(rows(result)["running"]["progress"], .5)

    def test_long_job_is_not_finished_by_small_remaining_work(self):
        result = simulate(config(gpus=1, horizon=1e9 - .05), [job("long", 0, 1e9)], {"name": "fifo"})
        self.assertEqual(result["jobs"][0]["status"], "running")
        self.assertIsNone(result["jobs"][0]["finish_time"])

    def test_nearby_arrival_does_not_finish_long_job_early(self):
        result = simulate(config(gpus=1), [job("long", 0, 1e9), job("short", 1e9 - .05, 1)], {"name": "fifo"})
        self.assertAlmostEqual(rows(result)["long"]["finish_time"], 1e9, delta=1e-6)
        self.assertAlmostEqual(rows(result)["short"]["start_time"], 1e9, delta=1e-6)

    def test_long_backfill_reservation_rejects_small_real_delay(self):
        result = simulate(config(gpus=2), [job("long", 0, 1e9), job("head", 1, 1, 2),
                                          job("candidate", 1, 1e9 - .95)], {"name": "easy_backfill"})
        self.assertAlmostEqual(rows(result)["head"]["start_time"], 1e9, delta=1e-6)
        self.assertGreater(rows(result)["candidate"]["start_time"], 1e9)

    def test_nearly_simultaneous_completions_do_not_stall_clock(self):
        # Regresses a real seed where a positive 5.55e-17 work residual had a
        # completion timestamp rounding to the current 420-second event.
        nodes = [{"id": str(n), "type": "A100", "gpus": 4, "memory_gb": 80, "speed": 1,
                  "idle_watts": 50, "busy_watts": 300} for n in range(2)]
        cfg = config(nodes=nodes)
        cfg["cluster"]["network"]["latency_us"] = 5
        durations = [120, 4080, 540, 9360, 4020, 300, 600, 420, 300, 4560]
        gpu_counts = [1, 4, 1, 4, 4, 1, 1, 1, 1, 8]
        jobs = [job(str(i), 0, duration, count, communication_gb=30000)
                for i, (duration, count) in enumerate(zip(durations, gpu_counts))]
        for item in jobs:
            item["collective_steps"] = 10000
        result = simulate(cfg, jobs, {"name": "easy_backfill"})
        self.assertEqual(result["metrics"]["completed_jobs"], 10)
        self.assertAlmostEqual(rows(result)["7"]["finish_time"], 420, delta=1e-6)
        self.assertAlmostEqual(rows(result)["8"]["finish_time"], 420, delta=1e-6)
        self.assertTrue(all(t["end"] > t["start"] for t in result["timeline"]))

    def test_heterogeneous_power_uses_actual_selected_device(self):
        nodes = [{"id": "n0", "type": "V100", "gpus": 1, "memory_gb": 32, "speed": 1,
                  "idle_watts": 50, "busy_watts": 200},
                 {"id": "n1", "type": "A100", "gpus": 1, "memory_gb": 80, "speed": 1,
                  "idle_watts": 60, "busy_watts": 400}]
        result = simulate(config(nodes=nodes), [job("a", 0, 10)], {"name": "fifo"})
        self.assertAlmostEqual(result["metrics"]["gpu_energy_kwh"], (200+60)*10/3600000)

    def test_inputs_are_unchanged_and_deterministic(self):
        cfg, jobs, scheduler = config(), [job("a", 0, 1)], {"name": "fifo"}
        before = copy.deepcopy((cfg, jobs, scheduler))
        a = simulate(cfg, jobs, scheduler)
        b = simulate(cfg, jobs, scheduler)
        self.assertEqual(a, b)
        self.assertEqual((cfg, jobs, scheduler), before)

    def test_impossible_job_rejected_even_beyond_horizon(self):
        with self.assertRaisesRegex(ValueError, "cannot fit"):
            simulate(config(gpus=1, horizon=2), [job("bad", 10, 2, 3)], {"name": "fifo"})


if __name__ == "__main__":
    unittest.main()
