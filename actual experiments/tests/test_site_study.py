"""Regression checks for converting the uploaded two-site source profiles."""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
from importlib.util import find_spec
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from gpu_experiments.config import validate_config
from gpu_experiments.site_study import build_cases, plot_results, run
from gpu_experiments.workloads import generate_workload


class SiteStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'studies' / 'datacenters.yaml'
        cls.study, cls.cases, cls.mappings, cls.sources = build_cases(path)

    def test_site_inventory_partition_and_network_mapping(self):
        mappings = {m['site_id']: m for m in self.mappings}
        self.assertEqual(mappings['site-a-reno']['source_total_gpus'], 1024)
        self.assertEqual(mappings['site-b-hohhot']['source_total_gpus'], 20000)
        for case in self.cases:
            config = validate_config(case['config'])
            source = mappings[case['site_id']]
            self.assertEqual(sum(n['gpus'] for n in config['cluster']['nodes']), 32)
            self.assertEqual(config['cluster']['network']['inter_node_gbps'], source['inter_node_gbps'])
            for node in config['cluster']['nodes']:
                self.assertEqual(node['memory_gb'], source['memory_gb_per_gpu'])
            self.assertEqual(config['cluster']['cooling']['compute_factor'], 1)

    def test_sites_and_speed_sensitivity_have_paired_jobs(self):
        reference = {}
        for case in self.cases:
            config = validate_config(case['config'])
            for seed in config['seeds']:
                jobs = generate_workload(config, seed)
                key = case['scenario'], seed
                if key in reference:
                    self.assertEqual(jobs, reference[key])
                reference[key] = jobs

    def test_proxy_changes_compute_speed_and_preserves_other_settings(self):
        self.assertEqual(len(self.cases), 16)
        for site in ['site-a-reno', 'site-b-hohhot']:
            cases = [c for c in self.cases if c['site_id'] == site and c['scenario'] == 'network']
            equal = next(c['config'] for c in cases if c['speed_model'] == 'equal_compute')
            proxy = next(c['config'] for c in cases if c['speed_model'] == 'fp16_peak_proxy')
            expected = 5 / .376 if site == 'site-a-reno' else 1
            self.assertAlmostEqual(proxy['cluster']['nodes'][0]['speed'], expected)
            self.assertEqual(equal['workload'], proxy['workload'])
            self.assertEqual(equal['cluster']['network'], proxy['cluster']['network'])
            self.assertEqual(equal['cluster']['nodes'][0]['speed'], 1)

    def test_report_uses_custom_study_settings_and_observed_seed_counts(self):
        study = deepcopy(self.study)
        topology, hardware, _ = self.sources
        study.update(topology=str(topology), hardware=str(hardware), seeds=[11], nodes_per_site=2,
                     scenarios=['small'], speed_models=['equal_compute'], target_utilization=.525,
                     idle_watts=65, pue=1.35)
        study['training']['count'] = 4
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'custom study.yaml'
            path.write_text(yaml.safe_dump(study), encoding='utf-8')
            output = Path(directory) / 'results'
            with patch('gpu_experiments.site_study.plot_results'), redirect_stdout(io.StringIO()):
                rows = run(path, output)
            self.assertEqual(len(rows), 8)
            self.assertEqual({row['gpu_count'] for row in rows}, {16})
            report = (output / 'RESULTS.md').read_text(encoding='utf-8')
            self.assertIn('1 paired seed per policy', report)
            self.assertIn('| site-a-reno | 2 | 16 | 1,024 |', report)
            self.assertIn('| site-b-hohhot | 2 | 16 | 20,000 |', report)
            self.assertIn('52.5% effective target runs', report)
            self.assertIn('65 W idle/GPU and common PUE 1.35', report)
            self.assertIn(f"'{path.resolve()}'", report)
            self.assertNotIn('FP16 peak-proxy sensitivity', report)
            with (output / 'site_comparison.csv').open(newline='', encoding='utf-8') as stream:
                for item in csv.DictReader(stream):
                    prefix = f"| small | equal_compute | {item['site_id']} | {item['scheduler']} |"
                    line = next(line for line in report.splitlines() if line.startswith(prefix))
                    self.assertTrue(line.endswith(f"| {item['runs_meeting_effective_target']}/1 |"))

    @unittest.skipUnless(find_spec('matplotlib'), 'Datacenter chart requires matplotlib')
    def test_chart_uses_executed_scenarios_and_fractional_target(self):
        mappings = [dict(site, simulated_gpus=16) for site in self.mappings]
        table = [dict(scenario='network', speed_model='fp16_peak_proxy', site_id=site['site_id'],
                      scheduler='fifo', effective_utilization=.42) for site in mappings]
        with patch('matplotlib.figure.Figure.savefig', autospec=True) as savefig:
            plot_results(table, Path('results'), mappings=mappings, target_percent=52.5, seed_count=1)
        figure = savefig.call_args.args[0]
        self.assertEqual([ax.get_title() for ax in figure.axes], ['network'])
        self.assertEqual(list(figure.axes[0].lines[0].get_ydata()), [52.5, 52.5])
        title = figure.texts[0].get_text()
        self.assertIn('fp16 peak proxy', title)
        self.assertIn('site-a-reno: 16 GPUs', title)
        self.assertIn('site-b-hohhot: 16 GPUs', title)
        self.assertTrue(title.endswith('1 seed'))


if __name__ == '__main__':
    unittest.main()
