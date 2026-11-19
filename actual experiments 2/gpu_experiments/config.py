"""Strict YAML configuration loading and normalization to seconds.

The four training generators mirror sources/gpu_scheduling_parameters.md.
No default below is a measured hardware calibration. Unknown or duplicate keys
are rejected so a misspelled experimental control cannot silently do nothing.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """An invalid or unsupported experiment configuration."""


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader: _UniqueLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            repeated = key in result
        except TypeError as exc:
            raise ConfigError("YAML mapping keys must be scalar strings") from exc
        if repeated:
            raise ConfigError(f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _dict(value: Any, location: str, allowed: set[str]) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{location} must be a mapping")
    if not all(isinstance(k, str) for k in value):
        raise ConfigError(f"{location} keys must be strings")
    unknown = set(value) - allowed
    if unknown:
        raise ConfigError(f"Unknown {location} keys: {', '.join(sorted(unknown))}")
    return value


def _number(value: Any, location: str, *, minimum: float = 0, positive: bool = False,
            maximum: float | None = None, integer: bool = False) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{location} must be a finite {'integer' if integer else 'number'}")
    if integer and not isinstance(value, int):
        raise ConfigError(f"{location} must be an integer")
    if value < minimum or (positive and value <= minimum):
        symbol = '>' if positive else '>='
        raise ConfigError(f"{location} must be {symbol} {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{location} must be <= {maximum}")
    return value


def _str(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{location} must be a nonempty string")
    return value


def _range(value: Any, location: str, *, factor: float = 1, integer: bool = False,
           minimum: float = 0, positive: bool = True, maximum: float | None = None) -> list:
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigError(f"{location} must be a two-element [minimum, maximum] list")
    vals = [_number(x, location, minimum=minimum, positive=positive,
                    maximum=maximum, integer=integer) for x in value]
    if vals[0] > vals[1]:
        raise ConfigError(f"{location} minimum exceeds maximum")
    return [x * factor for x in vals]


def _profile(value: Any, location: str, types: set[str]) -> dict:
    if not isinstance(value, dict) or not value:
        raise ConfigError(f"{location} must be a nonempty GPU-type throughput mapping")
    if any(not isinstance(k, str) or k not in types for k in value):
        raise ConfigError(f"{location} includes a GPU type absent from cluster.nodes")
    return {k: _number(v, f"{location}.{k}", positive=True) for k, v in value.items()}


_POLICIES = {
    'training': {'fifo', 'sjf', 'easy_backfill', 'tiresias_las', 'gavel_greedy'},
    'inference': {'fifo', 'rad', 'slai'},
    'database': {'fifo', 'multiqx'},
}
_GENERATORS = {
    'training': {'small', 'large', 'mixed', 'bursty', 'heterogeneous_training'},
    'inference': {'inference'}, 'database': {'database'},
}


def _normalize_jobs(jobs: Any, mode: str, factor: float, cluster: dict) -> list[dict]:
    if not isinstance(jobs, list):
        raise ConfigError('workload.jobs must be a list')
    result, ids = [], set()
    types = {n['type'] for n in cluster['nodes']}
    shared = {'id', 'arrival_time'}
    fields = {
        'training': {'duration', 'gpus', 'active_fraction', 'memory_gb', 'communication_gb',
                     'collective_steps', 'attained_service', 'throughput', 'work',
                     'job_id', 'arrival_time_minutes', 'duration_minutes', 'gpus_required'},
        'inference': {'prompt_tokens', 'output_tokens', 'memory_gb', 'ttft_slo', 'tbt_slo'},
        'database': {'duration', 'weighted_memory', 'compute_fraction', 'active_fraction'},
    }
    for index, item in enumerate(jobs):
        loc = f'workload.jobs[{index}]'
        item = copy.deepcopy(_dict(item, loc, shared | fields[mode]))
        for old, new in [('job_id', 'id'), ('gpus_required', 'gpus')]:
            if old in item:
                if new in item:
                    raise ConfigError(f'{loc} specifies both {old} and {new}')
                item[new] = item.pop(old)
        row = {'id': _str(item.get('id'), f'{loc}.id')}
        if row['id'] in ids:
            raise ConfigError(f"Duplicate job ID {row['id']!r}")
        ids.add(row['id'])
        for time_key in ['arrival_time'] + (['duration'] if mode != 'inference' else []):
            alias = time_key + '_minutes'
            if alias in item and time_key in item:
                raise ConfigError(f'{loc} specifies both {alias} and {time_key}')
            if alias in item:
                row[time_key] = _number(item[alias], f'{loc}.{alias}', positive=time_key=='duration') * 60
            else:
                default = 0 if time_key == 'arrival_time' else None
                # Profiled jobs need work and throughput; duration is a reference only.
                if time_key == 'duration' and 'throughput' in item and 'work' in item:
                    default = item['work'] / max(item['throughput'].values()) / factor if isinstance(item['throughput'],dict) and item['throughput'] and all(isinstance(v,(int,float)) and v>0 for v in item['throughput'].values()) and isinstance(item['work'],(int,float)) else None
                row[time_key] = _number(item.get(time_key, default), f'{loc}.{time_key}', positive=time_key=='duration') * factor
        if mode == 'training':
            row.update(gpus=_number(item.get('gpus', 1), f'{loc}.gpus', positive=True, integer=True),
                       active_fraction=_number(item.get('active_fraction', .9), f'{loc}.active_fraction', maximum=1),
                       memory_gb=_number(item.get('memory_gb', 0), f'{loc}.memory_gb'),
                       communication_gb=_number(item.get('communication_gb', 0), f'{loc}.communication_gb'),
                       collective_steps=_number(item.get('collective_steps', 0), f'{loc}.collective_steps', integer=True),
                       attained_service=_number(item.get('attained_service', 0), f'{loc}.attained_service'))
            if ('throughput' in item) != ('work' in item):
                raise ConfigError(f'{loc} requires both throughput and work')
            if 'throughput' in item:
                row['throughput'] = _profile(item['throughput'], f'{loc}.throughput', types)
                row['work'] = _number(item['work'], f'{loc}.work', positive=True)
                if row['gpus'] != 1:
                    raise ConfigError('Throughput-profile jobs currently require exactly one GPU')
            eligible = sum(n['gpus'] for n in cluster['nodes'] if n['memory_gb'] >= row['memory_gb']
                           and ('throughput' not in row or n['type'] in row['throughput']))
            if eligible < row['gpus']:
                raise ConfigError(f'{loc} cannot fit the cluster GPU/memory/type capacity')
        elif mode == 'inference':
            row.update(prompt_tokens=_number(item.get('prompt_tokens'), f'{loc}.prompt_tokens', positive=True, integer=True),
                       output_tokens=_number(item.get('output_tokens'), f'{loc}.output_tokens', positive=True, integer=True),
                       memory_gb=_number(item.get('memory_gb', 1), f'{loc}.memory_gb', positive=True),
                       ttft_slo=_number(item.get('ttft_slo', 1 / factor), f'{loc}.ttft_slo', positive=True) * factor,
                       tbt_slo=_number(item.get('tbt_slo', .05 / factor), f'{loc}.tbt_slo', positive=True) * factor)
        else:
            row.update(weighted_memory=_number(item.get('weighted_memory'), f'{loc}.weighted_memory', positive=True),
                       compute_fraction=_number(item.get('compute_fraction', .5), f'{loc}.compute_fraction', positive=True, maximum=1),
                       active_fraction=_number(item.get('active_fraction', .9), f'{loc}.active_fraction', maximum=1))
            if row['weighted_memory'] > max(n['memory_gb'] for n in cluster['nodes']):
                raise ConfigError(f'{loc}.weighted_memory exceeds every GPU capacity')
        result.append(row)
    return result


def validate_config(raw: Any) -> dict:
    """Validate raw YAML-compatible data and return an independent seconds config."""
    raw = copy.deepcopy(_dict(raw, 'top-level', {'schema_version','name','mode','seeds','time_unit',
                               'sources','cluster','simulation','workload','schedulers','model'}))
    if type(raw.get('schema_version')) is not int or raw.get('schema_version') != 1:
        raise ConfigError('schema_version must be 1')
    mode = raw.get('mode')
    if not isinstance(mode, str) or mode not in _POLICIES:
        raise ConfigError('mode must be training, inference, or database')
    unit = raw.get('time_unit', 'seconds')
    if not isinstance(unit, str) or unit not in ('seconds', 'minutes'):
        raise ConfigError('time_unit must be seconds or minutes')
    factor = 60 if unit == 'minutes' else 1
    config = {'schema_version': 1, 'name': _str(raw.get('name'), 'name'), 'mode': mode,
              'time_unit': 'seconds', 'input_time_unit': unit}
    seeds = raw.get('seeds', [1, 2, 3, 4, 5])
    if not isinstance(seeds, list) or not seeds:
        raise ConfigError('seeds must be a nonempty list of integers')
    config['seeds'] = [_number(s, 'seeds', integer=True) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ConfigError('seeds must be unique')
    sources = raw.get('sources', [])
    if not isinstance(sources, list):
        raise ConfigError('sources must be a list of file paths')
    config['sources'] = [_str(x, 'sources') for x in sources]
    c = _dict(raw.get('cluster'), 'cluster', {'nodes', 'network', 'cooling'})
    nodes = c.get('nodes')
    if not isinstance(nodes, list) or not nodes:
        raise ConfigError('cluster.nodes must be a nonempty list')
    normalized_nodes, node_ids = [], set()
    for i, node in enumerate(nodes):
        loc = f'cluster.nodes[{i}]'
        n = _dict(node, loc, {'id','type','gpus','memory_gb','speed','idle_watts','busy_watts'})
        n = {'id': _str(n.get('id'), loc+'.id'), 'type': _str(n.get('type', 'generic'), loc+'.type'),
             'gpus': _number(n.get('gpus'), loc+'.gpus', positive=True, integer=True),
             'memory_gb': _number(n.get('memory_gb', 80), loc+'.memory_gb', positive=True),
             'speed': _number(n.get('speed', 1), loc+'.speed', positive=True),
             'idle_watts': _number(n.get('idle_watts', 50), loc+'.idle_watts'),
             'busy_watts': _number(n.get('busy_watts', 300), loc+'.busy_watts')}
        if n['id'] in node_ids:
            raise ConfigError('cluster node IDs must be unique')
        if n['busy_watts'] < n['idle_watts']:
            raise ConfigError(loc+'.busy_watts must be >= idle_watts')
        node_ids.add(n['id'])
        normalized_nodes.append(n)
    network = _dict(c.get('network', {}), 'cluster.network', {'inter_node_gbps','intra_node_gbps','latency_us','contention'})
    if not isinstance(network.get('contention', True), bool):
        raise ConfigError('cluster.network.contention must be boolean')
    network = {'inter_node_gbps': _number(network.get('inter_node_gbps', 100), 'network.inter_node_gbps', positive=True),
               'intra_node_gbps': _number(network.get('intra_node_gbps', 600), 'network.intra_node_gbps', positive=True),
               'latency_us': _number(network.get('latency_us', 5), 'network.latency_us'),
               'contention': network.get('contention', True)}
    cooling = _dict(c.get('cooling', {}), 'cluster.cooling', {'pue','compute_factor'})
    cooling = {'pue': _number(cooling.get('pue', 1.2), 'cooling.pue', minimum=1),
               'compute_factor': _number(cooling.get('compute_factor', 1), 'cooling.compute_factor', positive=True, maximum=1)}
    config['cluster'] = {'nodes':normalized_nodes,'network':network,'cooling':cooling}
    sim = _dict(raw.get('simulation', {}), 'simulation', {'horizon','target_utilization'})
    config['simulation'] = {'horizon': None if sim.get('horizon') is None else _number(sim['horizon'], 'simulation.horizon', positive=True)*factor,
                            'target_utilization': _number(sim.get('target_utilization', .7), 'simulation.target_utilization', maximum=1)}
    model_fields = {'training':set(), 'inference':{'prefill_tokens_per_second','decode_tokens_per_second','batch_overhead','max_batch_size',
                         'prefill_active_fraction','decode_active_fraction','model_memory_gb','slack_threshold'}, 'database':{'max_concurrent'}}
    model = _dict(raw.get('model', {}), 'model', model_fields[mode])
    if mode == 'inference':
        config['model'] = {
            'prefill_tokens_per_second':_number(model.get('prefill_tokens_per_second', 10000), 'model.prefill_tokens_per_second',positive=True),
            'decode_tokens_per_second':_number(model.get('decode_tokens_per_second', 1000), 'model.decode_tokens_per_second',positive=True),
            'batch_overhead':_number(model.get('batch_overhead', .002/factor), 'model.batch_overhead')*factor,
            'max_batch_size':_number(model.get('max_batch_size', 8), 'model.max_batch_size',positive=True,integer=True),
            'prefill_active_fraction':_number(model.get('prefill_active_fraction', .9), 'model.prefill_active_fraction',maximum=1),
            'decode_active_fraction':_number(model.get('decode_active_fraction', .5), 'model.decode_active_fraction',maximum=1),
            'model_memory_gb':_number(model.get('model_memory_gb', 20), 'model.model_memory_gb'),
            'slack_threshold':_number(model.get('slack_threshold', .02/factor), 'model.slack_threshold')*factor,
        }
        if config['model']['model_memory_gb'] >= min(n['memory_gb'] for n in normalized_nodes):
            raise ConfigError('model.model_memory_gb must leave KV memory on every inference GPU')
    elif mode == 'database':
        config['model'] = {'max_concurrent':_number(model.get('max_concurrent',4), 'model.max_concurrent',positive=True,integer=True)}
    else:
        config['model'] = {}
    schedules = raw.get('schedulers')
    if not isinstance(schedules, list) or not schedules:
        raise ConfigError('schedulers must be a nonempty list of scheduler mappings')
    config['schedulers'], labels = [], set()
    for i, schedule in enumerate(schedules):
        loc = f'schedulers[{i}]'
        s = _dict(schedule, loc, {'name','label','placement','options'})
        if not isinstance(s.get('name'), str) or s.get('name') not in _POLICIES[mode]:
            raise ConfigError(f"{loc}.name is unsupported for {mode}; choose {sorted(_POLICIES[mode])}")
        label = _str(s.get('label', s['name']), loc+'.label')
        if label in labels:
            raise ConfigError('Scheduler labels must be unique')
        if '/' in label or '\\' in label or label in {'.','..'}:
            raise ConfigError('Scheduler labels must not contain path separators')
        labels.add(label)
        placement = s.get('placement', 'gavel_greedy' if s['name']=='gavel_greedy' else 'pack')
        if not isinstance(placement, str) or placement not in {'pack','spread','gavel_greedy'} or (mode!='training' and placement!='pack'):
            raise ConfigError(f'{loc}.placement is unsupported for {mode}')
        if s['name']=='gavel_greedy' and placement!='gavel_greedy':
            raise ConfigError('gavel_greedy scheduler requires gavel_greedy placement')
        _dict(s.get('options',{}), loc+'.options', set())
        config['schedulers'].append({'name':s['name'],'label':label,'placement':placement,'options':{}})
    workload = _dict(raw.get('workload'), 'workload', {'generator','jobs','count','mean_interarrival','small_count','small_duration','large_duration',
                  'duration_quantum','large_gpu_choices','burst_size','burst_interval','active_fraction','memory_gb','communication_gb','collective_steps',
                  'duration','prompt_tokens','output_tokens','ttft_slo','tbt_slo','weighted_memory','compute_fraction','throughput_profiles','work'})
    if 'jobs' in workload:
        if set(workload) != {'jobs'}:
            raise ConfigError('workload.jobs cannot be combined with generator settings')
        if 'seeds' not in raw:
            config['seeds'] = [1]
        elif len(config['seeds']) != 1:
            raise ConfigError('Explicit jobs are a fixed trace: specify exactly one seed, not duplicate replicates')
        config['workload'] = {'jobs':_normalize_jobs(workload['jobs'], mode, factor, config['cluster'])}
    else:
        generator = workload.get('generator')
        if not isinstance(generator, str) or generator not in _GENERATORS[mode]:
            raise ConfigError(f'workload.generator is unsupported for {mode}')
        common_fields = {'generator','count','mean_interarrival'}
        specific = {
            'small': {'small_duration','duration_quantum','active_fraction','memory_gb','communication_gb','collective_steps'},
            'large': {'large_duration','large_gpu_choices','duration_quantum','active_fraction','memory_gb','communication_gb','collective_steps'},
            'mixed': {'small_count','small_duration','large_duration','large_gpu_choices','duration_quantum','active_fraction','memory_gb','communication_gb','collective_steps'},
            'bursty': {'small_count','small_duration','large_duration','large_gpu_choices','duration_quantum','active_fraction','memory_gb','communication_gb','collective_steps','burst_size','burst_interval'},
            'heterogeneous_training': {'work','throughput_profiles','active_fraction','memory_gb'},
            'inference': {'prompt_tokens','output_tokens','memory_gb','ttft_slo','tbt_slo'},
            'database': {'duration','duration_quantum','weighted_memory','compute_fraction','active_fraction'},
        }
        invalid = set(workload) - common_fields - specific[generator]
        if invalid:
            raise ConfigError(f'workload fields unsupported for {generator}: {sorted(invalid)}')
        count = _number(workload.get('count',100), 'workload.count',positive=True,integer=True)
        gap_defaults = {'small':.94*60,'large':112.5*60,'mixed':28.83*60,'bursty':28.83*60,
                        'heterogeneous_training':20,'inference':.05,'database':1}
        w = {'generator':generator,'count':count,'mean_interarrival':_number(workload.get('mean_interarrival',gap_defaults[generator]/factor),'workload.mean_interarrival',positive=True)*factor}
        if mode == 'training':
            w.update(active_fraction=_number(workload.get('active_fraction',.9),'workload.active_fraction',maximum=1),
                     memory_gb=_number(workload.get('memory_gb',16),'workload.memory_gb'),
                     communication_gb=_number(workload.get('communication_gb',0),'workload.communication_gb'),
                     collective_steps=_number(workload.get('collective_steps',0),'workload.collective_steps',integer=True))
            if generator in {'small','mixed','bursty'}:
                w['small_duration'] = _range(workload.get('small_duration',[120/factor,600/factor]),'workload.small_duration',factor=factor)
            if generator in {'large','mixed','bursty'}:
                w['large_duration'] = _range(workload.get('large_duration',[3600/factor,10800/factor]),'workload.large_duration',factor=factor)
                choices = workload.get('large_gpu_choices',[4,8])
                if not isinstance(choices,list) or not choices:
                    raise ConfigError('workload.large_gpu_choices must be a nonempty integer list')
                w['large_gpu_choices'] = [_number(x,'workload.large_gpu_choices',positive=True,integer=True) for x in choices]
                if len(set(choices)) != len(choices):
                    raise ConfigError('workload.large_gpu_choices must be unique')
            if generator in {'mixed','bursty'}:
                w['small_count'] = _number(workload.get('small_count',count*3//4),'workload.small_count',integer=True,maximum=count)
            if generator=='bursty':
                w['burst_size'] = _number(workload.get('burst_size',10),'workload.burst_size',positive=True,integer=True)
                w['burst_interval'] = _number(workload.get('burst_interval',288.3*60/factor),'workload.burst_interval',positive=True)*factor
            if generator=='heterogeneous_training':
                w['work'] = _range(workload.get('work',[100,300]),'workload.work')
                profiles=workload.get('throughput_profiles')
                if not isinstance(profiles,list) or not profiles:
                    raise ConfigError('workload.throughput_profiles must be a nonempty list')
                w['throughput_profiles'] = [_profile(p,'workload.throughput_profiles',{n['type'] for n in normalized_nodes}) for p in profiles]
            if generator=='heterogeneous_training':
                w.pop('communication_gb')
                w.pop('collective_steps')
            else:
                w['duration_quantum'] = _number(workload.get('duration_quantum',60/factor),'workload.duration_quantum',positive=True)*factor
            for duration_key in ['small_duration','large_duration']:
                if duration_key in w:
                    lo,hi = w[duration_key]
                    if not math.isclose((hi-lo)/w['duration_quantum'], round((hi-lo)/w['duration_quantum']), abs_tol=1e-9):
                        raise ConfigError(f'workload.{duration_key} range must contain whole duration_quantum steps')
            capacity=sum(n['gpus'] for n in normalized_nodes if n['memory_gb']>=w['memory_gb'])
            needed=max(w.get('large_gpu_choices',[1]))
            if capacity<needed:
                raise ConfigError('Generated jobs cannot fit cluster GPU/memory capacity')
            if generator=='heterogeneous_training':
                for profile in w['throughput_profiles']:
                    if not any(n['type'] in profile and n['memory_gb']>=w['memory_gb'] for n in normalized_nodes):
                        raise ConfigError('A throughput profile has no memory-compatible device')
        elif mode=='inference':
            w.update(prompt_tokens=_range(workload.get('prompt_tokens',[32,512]),'workload.prompt_tokens',integer=True),
                     output_tokens=_range(workload.get('output_tokens',[4,32]),'workload.output_tokens',integer=True),
                     memory_gb=_number(workload.get('memory_gb',1),'workload.memory_gb',positive=True),
                     ttft_slo=_number(workload.get('ttft_slo',.5/factor),'workload.ttft_slo',positive=True)*factor,
                     tbt_slo=_number(workload.get('tbt_slo',.05/factor),'workload.tbt_slo',positive=True)*factor)
        else:
            w.update(duration=_range(workload.get('duration',[2/factor,10/factor]),'workload.duration',factor=factor),
                     duration_quantum=_number(workload.get('duration_quantum',1/factor),'workload.duration_quantum',positive=True)*factor,
                     weighted_memory=_range(workload.get('weighted_memory',[4,14]),'workload.weighted_memory'),
                     compute_fraction=_range(workload.get('compute_fraction',[.2,.6]),'workload.compute_fraction',maximum=1),
                     active_fraction=_number(workload.get('active_fraction',.9),'workload.active_fraction',maximum=1))
            if w['weighted_memory'][1]>max(n['memory_gb'] for n in normalized_nodes):
                raise ConfigError('Generated weighted memory exceeds every GPU capacity')
            if not math.isclose((w['duration'][1]-w['duration'][0])/w['duration_quantum'],round((w['duration'][1]-w['duration'][0])/w['duration_quantum']),abs_tol=1e-9):
                raise ConfigError('workload.duration range must contain whole duration_quantum steps')
        config['workload']=w
    # Validate scheduler-specific domain and memory feasibility even for future jobs.
    w=config['workload']
    if mode=='training' and any(s['placement']=='gavel_greedy' for s in config['schedulers']):
        if 'jobs' in w:
            if any(j['gpus']!=1 or 'throughput' not in j for j in w['jobs']):
                raise ConfigError('gavel_greedy requires one-GPU jobs with throughput and work')
        elif w['generator']!='heterogeneous_training':
            raise ConfigError('gavel_greedy requires heterogeneous_training or explicit throughput jobs')
    if mode=='inference':
        available=max(n['memory_gb'] for n in normalized_nodes)-config['model']['model_memory_gb']
        max_kv=max((j['memory_gb'] for j in w['jobs']),default=0) if 'jobs' in w else w['memory_gb']
        if max_kv>available:
            raise ConfigError('Inference request KV budget cannot fit any GPU after model memory')
    return config


def load_yaml(path: str | Path) -> dict:
    """Read a duplicate-safe YAML mapping without applying experiment defaults."""
    path = Path(path).resolve()
    try:
        raw = yaml.load(path.read_text(encoding='utf-8'), Loader=_UniqueLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f'Cannot load {path}: {exc}') from exc
    if not isinstance(raw, dict):
        raise ConfigError(f'{path} must contain a YAML mapping')
    return raw


def load_config(path: str | Path) -> dict:
    """Read a YAML file; fail clearly on duplicate keys and normalize time units."""
    path = Path(path).resolve()
    config = validate_config(load_yaml(path))
    config['_source_path'] = str(path)
    return config
