"""Independent analytic checks for accounting, query admission and reproducibility."""
import copy
import csv
import hashlib
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import yaml

from gpu_experiments.common import summarize
from gpu_experiments.database import multiqx_admission, simulate


def config(gpus=1, memory=16, horizon=None, limit=4, speed=1):
    return {'mode': 'database', 'cluster': {
        'nodes': [{'id': 'n0', 'type': 'generic', 'gpus': gpus,
                   'memory_gb': memory, 'speed': speed,
                   'idle_watts': 10, 'busy_watts': 100}],
        'network': {}, 'cooling': {'pue': 1.5, 'compute_factor': 1}},
        'simulation': {'horizon': horizon, 'target_utilization': .7},
        'model': {'max_concurrent': limit}}


def query(identifier, arrival=0, duration=4, memory=4, demand=.5, active=1):
    return {'id': identifier, 'arrival_time': arrival, 'duration': duration,
            'weighted_memory': memory, 'compute_fraction': demand,
            'active_fraction': active}


def by_id(result):
    return {j['id']: j for j in result['jobs']}


class CommonAccountingTests(unittest.TestCase):
    def test_time_integrals_not_event_averages(self):
        cfg = config(gpus=2, memory=10)
        jobs = [dict(id='a', arrival_time=2, start_time=2, finish_time=5, status='completed'),
                dict(id='b', arrival_time=2, start_time=5, finish_time=10, status='completed'),
                dict(id='c', arrival_time=3, start_time=None, finish_time=None, status='waiting'),
                dict(id='d', arrival_time=11, start_time=None, finish_time=None, status='not_arrived')]
        timeline = [
            dict(start=0, end=2, allocated_gpus=0, effective_gpus=0, queue_length=0,
                 memory_used_gb=0, power_watts=20),
            dict(start=2, end=5, allocated_gpus=2, effective_gpus=1, queue_length=2,
                 memory_used_gb=10, network_wait_gpus=.5, other_overhead_gpus=.5, power_watts=200),
            dict(start=5, end=10, allocated_gpus=1, effective_gpus=.25, queue_length=1,
                 memory_used_gb=5, network_wait_gpus=.25, other_overhead_gpus=.5, power_watts=110),
        ]
        metrics = summarize(cfg, jobs, timeline)
        for key, expected in {'allocated_gpu_seconds': 11, 'effective_gpu_seconds': 4.25,
                              'available_gpu_seconds': 20, 'utilization': .55,
                              'effective_utilization': .2125, 'mean_queue_length': 1.1,
                              'memory_utilization': .275, 'mean_queue_wait_seconds': 1.5,
                              'mean_turnaround_seconds': 5.5,
                              'oldest_unfinished_age_seconds': 7}.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(metrics[key], expected)
        self.assertAlmostEqual(metrics['gpu_energy_kwh'], 1190 / 3_600_000)
        self.assertAlmostEqual(metrics['energy_kwh'], 1190 * 1.5 / 3_600_000)
        self.assertAlmostEqual(sum(metrics[k] for k in [
            'idle_fraction', 'effective_utilization', 'network_wait_fraction',
            'other_overhead_fraction']), 1)
        self.assertEqual((metrics['completed_jobs'], metrics['unfinished_jobs'],
                          metrics['not_arrived_jobs'], metrics['latency_sample_count']), (2, 1, 1, 2))

    def test_empty_accounting_has_zero_counts_and_no_latency(self):
        metrics = summarize(config(), [], [])
        self.assertEqual(metrics['utilization'], 0)
        self.assertEqual(metrics['effective_utilization'], 0)
        self.assertEqual(metrics['duration_seconds'], 0)
        self.assertIsNone(metrics['mean_turnaround_seconds'])
        self.assertIsNone(metrics['energy_per_completed_job_kwh'])
        json.dumps(metrics, allow_nan=False)

    def test_invalid_gpu_bounds_and_noncontiguous_timeline_rejected(self):
        base = dict(start=0, end=1, allocated_gpus=1, effective_gpus=.5, queue_length=0)
        for update in [{'allocated_gpus': 2}, {'effective_gpus': 2},
                       {'effective_gpus': -.1}, {'allocated_gpus': math.inf},
                       {'start': .01}, {'end': -1}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                summarize(config(), [], [{**base, **update}])

    def test_nonfinite_times_and_invalid_auxiliary_counts_rejected(self):
        base = dict(start=0, end=1, allocated_gpus=1, effective_gpus=.5, queue_length=0)
        for update in [{'end': math.nan}, {'end': math.inf}, {'queue_length': -1},
                       {'queue_length': math.nan}, {'memory_used_gb': -1},
                       {'memory_used_gb': math.inf}, {'network_wait_gpus': -1},
                       {'network_wait_gpus': 1}, {'power_watts': math.nan},
                       {'other_overhead_gpus': 0}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                summarize(config(), [], [{**base, **update}])


class DatabaseAnalyticTests(unittest.TestCase):
    def test_two_queries_share_compute_and_survivor_recovers(self):
        # Both demand a full GPU. Half-speed sharing ends at 8, then b needs 4 s.
        result = simulate(config(), [query('a', duration=4, demand=1),
                                     query('b', duration=8, demand=1)], {'name': 'multiqx'})
        self.assertEqual(by_id(result)['a']['finish_time'], 8)
        self.assertEqual(by_id(result)['b']['finish_time'], 12)
        self.assertEqual(result['metrics']['utilization'], 1)
        self.assertEqual(result['metrics']['effective_utilization'], 1)
        self.assertAlmostEqual(result['metrics']['mean_concurrent_queries'], 20 / 12)
        self.assertTrue(all(x['effective_gpus'] <= x['allocated_gpus'] <= 1 for x in result['timeline']))

    def test_memory_hol_blocking_distinguishes_fifo_and_multiqx(self):
        jobs = [query('running', duration=4, memory=6, demand=.25),
                query('head', arrival=1, duration=2, memory=8, demand=.25),
                query('small', arrival=1, duration=1, memory=4, demand=.25)]
        fifo = simulate(config(memory=10), jobs, {'name': 'fifo'})
        multi = simulate(config(memory=10), jobs, {'name': 'multiqx'})
        self.assertEqual(by_id(fifo)['small']['start_time'], 6)
        self.assertEqual(by_id(multi)['small']['start_time'], 1)
        self.assertEqual(by_id(multi)['head']['start_time'], 4)
        for result in [fifo, multi]:
            self.assertTrue(all(x['memory_used_gb'] <= 10 for x in result['timeline']))

    def test_remaining_concurrency_accounts_for_running_queries(self):
        jobs = [query('a'), query('b'), query('c', arrival=1, duration=1)]
        result = simulate(config(limit=2), jobs, {'name': 'multiqx'})
        self.assertEqual(by_id(result)['c']['start_time'], 4)
        self.assertEqual(result['metrics']['peak_concurrent_queries'], 2)

    def test_fractional_demand_and_active_fraction_define_effective_utilization(self):
        result = simulate(config(), [query('a', demand=.5, active=.5)], {'name': 'fifo'})
        self.assertEqual(result['metrics']['utilization'], 1)
        self.assertEqual(result['metrics']['effective_utilization'], .25)
        self.assertEqual(result['metrics']['allocated_gpu_seconds'], 4)
        self.assertEqual(result['metrics']['effective_gpu_seconds'], 1)

    def test_memory_is_per_device_not_pooled(self):
        with self.assertRaisesRegex(ValueError, 'fit'):
            simulate(config(gpus=2, memory=4), [query('large', memory=6)], {'name': 'multiqx'})

    def test_decimal_memory_roundoff_does_not_serialize_queries(self):
        result = simulate(config(memory=.3), [query('a', memory=.1), query('b', memory=.2)], {'name': 'multiqx'})
        self.assertEqual(by_id(result)['b']['start_time'], 0)
        self.assertEqual(result['metrics']['peak_concurrent_queries'], 2)

    def test_initial_idle_and_fixed_idle_tail_are_counted(self):
        result = simulate(config(horizon=10), [query('a', arrival=2, duration=3)], {'name': 'fifo'})
        self.assertEqual(by_id(result)['a']['finish_time'], 5)
        self.assertEqual(result['metrics']['duration_seconds'], 10)
        self.assertAlmostEqual(result['metrics']['utilization'], .3)
        self.assertAlmostEqual(result['metrics']['effective_utilization'], .15)
        self.assertAlmostEqual(result['metrics']['gpu_energy_kwh'], (7*10+3*100)/3_600_000)

    def test_completion_at_cutoff_counted_without_new_launch(self):
        result = simulate(config(horizon=4), [query('a'), query('b', arrival=4)], {'name': 'fifo'})
        self.assertEqual(by_id(result)['a']['status'], 'completed')
        self.assertEqual(by_id(result)['b']['status'], 'waiting')
        self.assertIsNone(by_id(result)['b']['start_time'])

    def test_empty_workload_and_future_only_workload(self):
        for horizon in [None, 10]:
            result = simulate(config(horizon=horizon), [], {'name': 'multiqx'})
            self.assertEqual(result['metrics']['duration_seconds'], horizon or 0)
            self.assertEqual(result['metrics']['completed_jobs'], 0)
            self.assertEqual(result['metrics']['utilization'], 0)
        future = simulate(config(horizon=5), [query('future', arrival=8)], {'name': 'fifo'})
        self.assertEqual(future['metrics']['not_arrived_jobs'], 1)
        self.assertEqual(future['metrics']['arrived_jobs'], 0)

    def test_large_horizon_keeps_small_remaining_fraction_unfinished(self):
        result = simulate(config(horizon=1e9-.05), [query('long', duration=1e9)], {'name': 'fifo'})
        self.assertEqual(by_id(result)['long']['status'], 'running')
        self.assertGreater(by_id(result)['long']['remaining_duration'], 0)

    def test_small_positive_horizon_not_erased_by_fixed_epsilon(self):
        result = simulate(config(horizon=5e-10), [query('a', duration=1)], {'name': 'fifo'})
        self.assertEqual(result['metrics']['duration_seconds'], 5e-10)
        self.assertEqual(result['metrics']['utilization'], 1)

    def test_near_arrival_is_not_admitted_early(self):
        result = simulate(config(horizon=1e-8), [query('a', arrival=5e-10, duration=1)], {'name': 'fifo'})
        self.assertEqual(by_id(result)['a']['start_time'], 5e-10)

    def test_small_uncompleted_duration_is_not_counted_complete(self):
        result = simulate(config(horizon=9.5e-9), [query('a', duration=1e-8)], {'name': 'fifo'})
        self.assertEqual(by_id(result)['a']['status'], 'running')
        self.assertIsNone(by_id(result)['a']['finish_time'])

    def test_equal_arrivals_preserve_input_order_not_identifier_order(self):
        result = simulate(config(limit=1), [query('z-first'), query('a-second')], {'name': 'fifo'})
        self.assertEqual(by_id(result)['z-first']['start_time'], 0)
        self.assertEqual(by_id(result)['a-second']['start_time'], 4)
        self.assertEqual(multiqx_admission([query('z-first'), query('a-second')], 4, 1), ['z-first'])

    def test_slowdown_normalizes_selected_hardware_and_cooling(self):
        cfg = config(speed=2)
        cfg['cluster']['cooling']['compute_factor'] = .8
        result = simulate(cfg, [query('a')], {'name': 'fifo'})
        self.assertEqual(by_id(result)['a']['finish_time'], 2.5)
        self.assertEqual(result['metrics']['mean_slowdown'], 1)

    def test_inputs_unchanged_and_repeatable(self):
        cfg, jobs, scheduler = config(), [query('a')], {'name': 'multiqx'}
        before = copy.deepcopy((cfg, jobs, scheduler))
        self.assertEqual(simulate(cfg, jobs, scheduler), simulate(cfg, jobs, scheduler))
        self.assertEqual((cfg, jobs, scheduler), before)

    def test_bad_scheduler_duplicate_queries_and_invalid_numbers_fail(self):
        with self.assertRaises(ValueError):
            simulate(config(), [], {'name': 'rad'})
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            simulate(config(), [query('same'), query('same')], {'name': 'fifo'})
        for update in [{'duration': 0}, {'duration': math.nan}, {'weighted_memory': -1},
                       {'compute_fraction': 1.1}, {'arrival_time': -.01}, {'active_fraction': True}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                simulate(config(), [{**query('bad'), **update}], {'name': 'fifo'})


class RunnerTests(unittest.TestCase):
    def write_fixture(self, directory, **changes):
        cfg = config(gpus=2)
        cfg.update(schema_version=1, name='audit fixture', time_unit='seconds', seeds=[2, 3],
                   sources=['research.md'], schedulers=[{'name': 'fifo'}, {'name': 'multiqx'}],
                   workload={'generator': 'database', 'count': 4, 'mean_interarrival': .5,
                             'duration': [1, 3], 'duration_quantum': 1,
                             'weighted_memory': [1, 6], 'compute_fraction': [.25, .75],
                             'active_fraction': .8})
        cfg.update(changes)
        directory = Path(directory)
        (directory/'research.md').write_text('Synthetic audit input.\n')
        path = directory/'experiment.yaml'
        path.write_text(yaml.safe_dump(cfg))
        return path

    def test_actual_runs_have_paired_workloads_and_reproducible_artifacts(self):
        from gpu_experiments.runner import run_experiment, digest
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_fixture(root)
            rows_a = run_experiment(path, root/'a')
            rows_b = run_experiment(path, root/'b')
            self.assertEqual(rows_a, rows_b)
            self.assertEqual(len(rows_a), 4)
            hashes = []
            for seed in [2, 3]:
                workload = json.loads((root/'a'/f'seed_{seed}'/'workload.json').read_text())
                hashes.append(digest(workload))
                for policy in ['fifo', 'multiqx']:
                    manifest = json.loads((root/'a'/f'seed_{seed}'/policy/'manifest.json').read_text())
                    self.assertEqual(manifest['workload_sha256'], digest(workload))
                    self.assertEqual(manifest['time_unit'], 'seconds')
                    source = manifest['sources'][0]
                    snapshot = root/'a'/source['snapshot']
                    self.assertEqual(source['sha256'], hashlib.sha256(snapshot.read_bytes()).hexdigest())
            self.assertNotEqual(hashes[0], hashes[1])
            self.assertEqual((root/'a'/'input.yaml').read_bytes(), path.read_bytes())
            self.assertEqual((root/'a'/'summary.csv').read_bytes(), (root/'b'/'summary.csv').read_bytes())
            with (root/'a'/'paired_differences.csv').open() as stream:
                differences = list(csv.DictReader(stream))
            self.assertTrue(differences)
            self.assertEqual({row['baseline'] for row in differences}, {'fifo'})

    def test_nonempty_output_and_sanitized_label_collision_rejected(self):
        from gpu_experiments.runner import run_experiment
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_fixture(root)
            output = root/'out'
            output.mkdir()
            sentinel = output/'existing.txt'
            sentinel.write_text('keep me')
            with self.assertRaisesRegex(ValueError, 'nonempty'):
                run_experiment(path, output)
            self.assertEqual(sentinel.read_text(), 'keep me')
            path = self.write_fixture(root, schedulers=[{'name': 'fifo', 'label': 'a b'},
                                                       {'name': 'multiqx', 'label': 'a_b'}])
            with self.assertRaisesRegex(ValueError, 'collide'):
                run_experiment(path, root/'new')
            self.assertFalse((root/'new').exists())

    def test_suite_overrides_change_capacity_without_changing_trace(self):
        from gpu_experiments.runner import run_suite
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_fixture(root)
            suite = {'schema_version': 1, 'name': 'paired limits', 'experiments': [
                {'name': 'serial', 'config': 'experiment.yaml', 'overrides': {'model': {'max_concurrent': 1}}},
                {'name': 'concurrent', 'config': 'experiment.yaml', 'overrides': {'model': {'max_concurrent': 4}}}]}
            path = root/'suite.yaml'
            path.write_text(yaml.safe_dump(suite))
            rows = run_suite(path, root/'suite-output')
            self.assertEqual(len(rows), 8)
            for seed in [2, 3]:
                a = root/'suite-output'/'serial'/f'seed_{seed}'/'workload.json'
                b = root/'suite-output'/'concurrent'/f'seed_{seed}'/'workload.json'
                self.assertEqual(a.read_bytes(), b.read_bytes())
            resolved = json.loads((root/'suite-output'/'serial'/'resolved_config.json').read_text())
            self.assertEqual(resolved['model']['max_concurrent'], 1)

    def test_aggregation_missing_values_and_single_seed_uncertainty(self):
        from gpu_experiments.runner import aggregate, paired_differences
        rows = [{'seed': 1, 'scheduler': 'fifo', 'utilization': .5, 'mean_turnaround_seconds': None},
                {'seed': 1, 'scheduler': 'multiqx', 'utilization': .75, 'mean_turnaround_seconds': None}]
        aggregated = aggregate(rows)
        self.assertEqual(len(aggregated), 2)
        self.assertTrue(all(x['sample_std'] is None for x in aggregated))
        self.assertEqual(paired_differences(rows)[0]['difference'], .25)

    def test_cli_validate_and_missing_path_error(self):
        from gpu_experiments.__main__ import main
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_fixture(directory)
            with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
                status = main(['validate', str(path)])
            self.assertEqual(status, 0, stderr.getvalue())
            self.assertIn('Valid:', stdout.getvalue())
            with redirect_stderr(io.StringIO()) as stderr:
                status = main(['validate', str(Path(directory)/'missing.yaml')])
            self.assertEqual(status, 2)
            self.assertIn('Error:', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
