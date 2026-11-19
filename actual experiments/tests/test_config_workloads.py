import copy
from pathlib import Path
import tempfile
import unittest

from gpu_experiments.config import ConfigError, load_config, load_yaml, validate_config
from gpu_experiments.workloads import generate_workload

ROOT=Path(__file__).resolve().parents[1]


def base(mode='training'):
    return {'schema_version':1,'name':'test','mode':mode,'time_unit':'seconds',
            'cluster':{'nodes':[{'id':'n0','type':'A100','gpus':8,'memory_gb':80}]},
            'schedulers':[{'name':'fifo'}],
            'workload':{'generator':'small' if mode=='training' else mode,'count':10}}


class ConfigWorkloadTests(unittest.TestCase):
    def test_all_example_configs_load_generate(self):
        paths=[p for p in (ROOT/'configs').glob('*.yaml') if 'mode' in load_yaml(p)]
        self.assertGreaterEqual(len(paths),8)
        for path in paths:
            with self.subTest(path=path.name):
                c=load_config(path);jobs=generate_workload(c,1)
                self.assertEqual(len(jobs),c['workload']['count'])
                self.assertEqual(jobs[0]['arrival_time'],0)
                self.assertEqual(c['time_unit'],'seconds')

    def test_exact_source_parameter_scenarios(self):
        for kind,gap in {'small':.94,'large':112.5,'mixed':28.83,'bursty':28.83}.items():
            c=load_config(ROOT/'configs'/f'training_{kind}.yaml')
            self.assertEqual(c['workload']['count'],100)
            self.assertEqual(sum(n['gpus'] for n in c['cluster']['nodes']),8)
            self.assertAlmostEqual(c['workload']['mean_interarrival'],gap*60)
            jobs=generate_workload(c,12)
            for j in jobs:
                self.assertEqual(j['duration']%60,0)
                if j['gpus']==1:self.assertTrue(120<=j['duration']<=600)
                else:
                    self.assertIn(j['gpus'],[4,8]);self.assertTrue(3600<=j['duration']<=10800)
            if kind in {'mixed','bursty'}:self.assertEqual(sum(j['gpus']==1 for j in jobs),75)

    def test_bursty_changes_only_arrivals(self):
        a=load_config(ROOT/'configs/training_mixed.yaml');b=load_config(ROOT/'configs/training_bursty.yaml')
        for seed in [1,2,17,1024]:
            for i,(m,r) in enumerate(zip(generate_workload(a,seed),generate_workload(b,seed))):
                self.assertAlmostEqual(r['arrival_time'],(i//10)*288.3*60)
                self.assertEqual({k:v for k,v in m.items() if k!='arrival_time'},
                                 {k:v for k,v in r.items() if k!='arrival_time'})

    def test_arrival_sweep_preserves_attributes(self):
        a=load_config(ROOT/'configs/training_mixed.yaml');b=copy.deepcopy(a)
        b['workload']['mean_interarrival']*=2
        for x,y in zip(generate_workload(a,4),generate_workload(b,4)):
            self.assertAlmostEqual(y['arrival_time'],2*x['arrival_time'])
            self.assertEqual({k:v for k,v in x.items() if k!='arrival_time'},
                             {k:v for k,v in y.items() if k!='arrival_time'})

    def test_reproducible_independent_generation(self):
        c=load_config(ROOT/'configs/training_mixed.yaml');before=copy.deepcopy(c)
        a=generate_workload(c,7)
        self.assertEqual(a,generate_workload(c,7));self.assertNotEqual(a,generate_workload(c,8))
        a[0]['duration']=0
        self.assertNotEqual(a,generate_workload(c,7));self.assertEqual(c,before)

    def test_unit_conversion_all_times_not_rates_memory(self):
        r=base('inference');r['time_unit']='minutes';r['simulation']={'horizon':2}
        r['model']={'batch_overhead':.01,'slack_threshold':.02,'prefill_tokens_per_second':123,'decode_tokens_per_second':45}
        r['workload']={'generator':'inference','count':2,'mean_interarrival':.5,'ttft_slo':1,'tbt_slo':.1,'memory_gb':2}
        c=validate_config(r)
        self.assertEqual(c['simulation']['horizon'],120)
        self.assertEqual(c['model']['batch_overhead'],.6);self.assertEqual(c['model']['slack_threshold'],1.2)
        self.assertEqual(c['model']['prefill_tokens_per_second'],123);self.assertEqual(c['model']['decode_tokens_per_second'],45)
        self.assertEqual(c['workload']['mean_interarrival'],30);self.assertEqual(c['workload']['ttft_slo'],60)
        self.assertEqual(c['workload']['tbt_slo'],6);self.assertEqual(c['workload']['memory_gb'],2)

    def test_source_record_aliases(self):
        r=base();r['workload']={'jobs':[{'job_id':'x','arrival_time_minutes':2,'duration_minutes':3,'gpus_required':4}]}
        c=validate_config(r);j=generate_workload(c,1)[0]
        self.assertEqual((j['id'],j['arrival_time'],j['duration'],j['gpus']),('x',120,180,4))
        self.assertEqual(c['seeds'],[1]);j['duration']=0
        self.assertEqual(generate_workload(c,42)[0]['duration'],180)

    def test_explicit_minutes_attained_service_is_gpu_seconds(self):
        r=base();r['time_unit']='minutes'
        r['workload']={'jobs':[{'id':'x','arrival_time':2,'duration':3,'gpus':2,'attained_service':7}]}
        j=generate_workload(validate_config(r),1)[0]
        self.assertEqual(j['arrival_time'],120);self.assertEqual(j['duration'],180)
        self.assertEqual(j['attained_service'],7)

    def test_yaml_duplicates_and_parser_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.yaml'
            for text in ['name: a\nname: b\n','name: [\n','1: value\n','- list\n']:
                p.write_text(text)
                with self.assertRaises(ConfigError):load_yaml(p)

    def test_unknown_keys_rejected(self):
        for key in [None,'cluster','simulation','model','workload']:
            r=base()
            if key is None:r['typo']=1
            else:r.setdefault(key,{})['typo']=1
            with self.subTest(key=key),self.assertRaises(ConfigError):validate_config(r)
        r=base();r['cluster']['nodes'][0]['memroy_gb']=16
        with self.assertRaises(ConfigError):validate_config(r)
        r=base();r['schedulers'][0]['options']={'typo':1}
        with self.assertRaises(ConfigError):validate_config(r)

    def test_numeric_constraints(self):
        for value in [float('nan'),float('inf'),-float('inf'),True,-1,0]:
            r=base();r['workload']['mean_interarrival']=value
            with self.subTest(value=value),self.assertRaises(ConfigError):validate_config(r)
        for value in [1.0,False,-2,0]:
            r=base();r['cluster']['nodes'][0]['gpus']=value
            with self.assertRaises(ConfigError):validate_config(r)

    def test_categories_malformed_values(self):
        r=base('inference');r['schedulers']=[{'name':'easy_backfill'}]
        with self.assertRaises(ConfigError):validate_config(r)
        r=base();r['workload']['generator']='database'
        with self.assertRaises(ConfigError):validate_config(r)
        for value in [[],{},None,'other']:
            r=base();r['mode']=value
            with self.assertRaises(ConfigError):validate_config(r)

    def test_impossible_future_job_still_rejected(self):
        r=base();r['simulation']={'horizon':1}
        r['workload']={'jobs':[{'id':'future','arrival_time':100,'duration':1,'gpus':9}]}
        with self.assertRaises(ConfigError):validate_config(r)

    def test_inference_memory_counts_model_and_requests(self):
        r=base('inference');r['cluster']['nodes'][0]['memory_gb']=24
        r['model']={'model_memory_gb':20};r['workload']['memory_gb']=5
        with self.assertRaises(ConfigError):validate_config(r)
        r['workload']['memory_gb']=4;validate_config(r)

    def test_gavel_single_gpu_profiles(self):
        r=base();r['schedulers']=[{'name':'gavel_greedy'}]
        with self.assertRaises(ConfigError):validate_config(r)
        r['workload']={'jobs':[{'id':'a','gpus':1,'work':100,'throughput':{'A100':2}}]}
        c=validate_config(r)
        self.assertEqual(c['workload']['jobs'][0]['duration'],50)
        self.assertEqual(c['schedulers'][0]['placement'],'gavel_greedy')
        r['workload']['jobs'][0]['gpus']=2
        with self.assertRaises(ConfigError):validate_config(r)

    def test_no_pseudoreplicates_for_fixed_trace(self):
        r=base();r['seeds']=[1,2];r['workload']={'jobs':[{'id':'a','duration':1}]}
        with self.assertRaises(ConfigError):validate_config(r)

    def test_duplicate_ids_and_alias_collisions(self):
        r=base()
        for jobs in [[{'id':'a','duration':1},{'id':'a','duration':2}],
                     [{'id':'a','job_id':'b','duration':1}],
                     [{'id':'a','arrival_time':1,'arrival_time_minutes':2,'duration':1}]]:
            r['workload']={'jobs':jobs}
            with self.assertRaises(ConfigError):validate_config(r)

    def test_noninteger_duration_quantum_rejected(self):
        r=base();r['workload']['small_duration']=[1,2];r['workload']['duration_quantum']=.3
        with self.assertRaises(ConfigError):validate_config(r)

    def test_normalized_roundtrip(self):
        for p in (ROOT/'configs').glob('*.yaml'):
            if 'mode' not in load_yaml(p):continue
            with self.subTest(path=p.name):
                c=load_config(p);r=copy.deepcopy(c)
                r.pop('input_time_unit');r.pop('_source_path')
                normalized=validate_config(r)
                for key in ['workload','model','cluster','simulation','schedulers']:
                    self.assertEqual(c[key],normalized[key])


if __name__=='__main__':unittest.main()
