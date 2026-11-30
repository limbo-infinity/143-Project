"""Regression checks for converting the uploaded two-site source profiles."""
from copy import deepcopy
from pathlib import Path
import unittest

from gpu_experiments.config import validate_config
from gpu_experiments.site_study import build_cases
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


if __name__ == '__main__':
    unittest.main()
