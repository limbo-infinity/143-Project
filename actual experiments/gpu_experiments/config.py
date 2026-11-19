"""Strict YAML loading and seconds normalization for reproducible experiments."""
from __future__ import annotations
import copy
import math
from pathlib import Path
import yaml


class ConfigError(ValueError):
    """Invalid, unsupported, or physically infeasible configuration."""


class _UniqueLoader(yaml.SafeLoader):
    pass


def _yaml_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ConfigError('YAML mapping keys must be strings')
        if key in result:
            raise ConfigError(f'Duplicate YAML key {key!r} at line {key_node.start_mark.line+1}')
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _yaml_mapping)


def _mapping(value, where, keys):
    if not isinstance(value, dict):
        raise ConfigError(f'{where} must be a mapping')
    if any(not isinstance(k, str) for k in value):
        raise ConfigError(f'{where} keys must be strings')
    extra = set(value)-set(keys)
    if extra:
        raise ConfigError(f'Unknown {where} keys: {sorted(extra)}')
    return value


def _number(value, where, *, positive=False, maximum=None, minimum=0, integer=False):
    try:
        finite = isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (integer and not isinstance(value,int)):
        raise ConfigError(f'{where} must be a finite {"integer" if integer else "number"}')
    if value < minimum or (positive and value <= minimum) or (maximum is not None and value > maximum):
        raise ConfigError(f'{where} is outside its allowed range')
    return value


def _text(value, where):
    if not isinstance(value,str) or not value.strip():
        raise ConfigError(f'{where} must be a nonempty string')
    return value


def _choice(value, where, choices):
    if not isinstance(value,str) or value not in choices:
        raise ConfigError(f'{where} must be one of {sorted(choices)}')
    return value


def _range(value, where, *, factor=1, integer=False, maximum=None):
    if not isinstance(value,list) or len(value)!=2:
        raise ConfigError(f'{where} must be [minimum, maximum]')
    a,b = [_number(v,where,positive=True,integer=integer,maximum=maximum) for v in value]
    if a>b:
        raise ConfigError(f'{where} minimum exceeds maximum')
    return [a*factor,b*factor]


def _profile(value, where, types):
    if not isinstance(value,dict) or not value:
        raise ConfigError(f'{where} must map GPU types to positive throughput')
    if any(not isinstance(k,str) or k not in types for k in value):
        raise ConfigError(f'{where} includes a GPU type absent from the cluster')
    return {k:_number(v,where+'.'+k,positive=True) for k,v in value.items()}


POLICIES = {'training':{'fifo','sjf','easy_backfill','tiresias_las','gavel_greedy'},
            'inference':{'fifo','rad','slai'},'database':{'fifo','multiqx'}}
GENERATORS = {'training':{'small','large','mixed','bursty','heterogeneous_training'},
              'inference':{'inference'},'database':{'database'}}


def _jobs(values, mode, factor, nodes):
    if not isinstance(values,list):
        raise ConfigError('workload.jobs must be a list')
    extra = {
        'training':{'duration','gpus','active_fraction','memory_gb','communication_gb','collective_steps',
                    'attained_service','throughput','work','job_id','gpus_required','arrival_time_minutes','duration_minutes'},
        'inference':{'prompt_tokens','output_tokens','memory_gb','ttft_slo','tbt_slo'},
        'database':{'duration','weighted_memory','compute_fraction','active_fraction'},
    }
    result,seen=[],set()
    for index,item in enumerate(values):
        where=f'workload.jobs[{index}]'
        item=copy.deepcopy(_mapping(item,where,{'id','arrival_time'}|extra[mode]))
        for old,new in [('job_id','id'),('gpus_required','gpus')]:
            if old in item:
                if new in item:raise ConfigError(f'{where} specifies both {old} and {new}')
                item[new]=item.pop(old)
        ident=_text(item.get('id'),where+'.id')
        if ident in seen:raise ConfigError(f'Duplicate job ID {ident!r}')
        seen.add(ident)
        row={'id':ident}
        if mode=='training' and ('throughput' in item)!=('work' in item):
            raise ConfigError(f'{where} needs both throughput and work')
        if 'throughput' in item:
            row['throughput']=_profile(item['throughput'],where+'.throughput',{n['type'] for n in nodes})
            row['work']=_number(item['work'],where+'.work',positive=True)
        for key in ['arrival_time']+(['duration'] if mode!='inference' else []):
            alias=key+'_minutes'
            if key in item and alias in item:raise ConfigError(f'{where} specifies both {key} and {alias}')
            default=0 if key=='arrival_time' else (row['work']/max(row['throughput'].values())/factor if 'throughput' in row else None)
            row[key]=(_number(item[alias],where+'.'+alias,positive=key=='duration')*60 if alias in item else
                      _number(item.get(key,default),where+'.'+key,positive=key=='duration')*factor)
        if mode=='training':
            row.update(gpus=_number(item.get('gpus',1),where+'.gpus',positive=True,integer=True),
                       active_fraction=_number(item.get('active_fraction',.9),where+'.active_fraction',maximum=1),
                       memory_gb=_number(item.get('memory_gb',0),where+'.memory_gb'),
                       communication_gb=_number(item.get('communication_gb',0),where+'.communication_gb'),
                       collective_steps=_number(item.get('collective_steps',0),where+'.collective_steps',integer=True),
                       attained_service=_number(item.get('attained_service',0),where+'.attained_service'))
            if 'throughput' in row and row['gpus']!=1:raise ConfigError('Profile jobs require exactly one GPU')
            available=sum(n['gpus'] for n in nodes if n['memory_gb']>=row['memory_gb'] and ('throughput' not in row or n['type'] in row['throughput']))
            if available<row['gpus']:raise ConfigError(f'{where} cannot fit GPU/type/memory capacity')
        elif mode=='inference':
            row.update(prompt_tokens=_number(item.get('prompt_tokens'),where+'.prompt_tokens',positive=True,integer=True),
                       output_tokens=_number(item.get('output_tokens'),where+'.output_tokens',positive=True,integer=True),
                       memory_gb=_number(item.get('memory_gb',1),where+'.memory_gb',positive=True),
                       ttft_slo=_number(item.get('ttft_slo',1/factor),where+'.ttft_slo',positive=True)*factor,
                       tbt_slo=_number(item.get('tbt_slo',.05/factor),where+'.tbt_slo',positive=True)*factor)
        else:
            row.update(weighted_memory=_number(item.get('weighted_memory'),where+'.weighted_memory',positive=True),
                       compute_fraction=_number(item.get('compute_fraction',.5),where+'.compute_fraction',positive=True,maximum=1),
                       active_fraction=_number(item.get('active_fraction',.9),where+'.active_fraction',maximum=1))
            if row['weighted_memory']>max(n['memory_gb'] for n in nodes):raise ConfigError(f'{where} cannot fit GPU memory')
        result.append(row)
    return result


def validate_config(raw):
    """Validate raw input; return a fresh normalized config with seconds units."""
    raw=copy.deepcopy(_mapping(raw,'top-level',{'schema_version','name','mode','seeds','time_unit','sources','cluster','simulation','workload','schedulers','model'}))
    if type(raw.get('schema_version')) is not int or raw['schema_version']!=1:raise ConfigError('schema_version must be 1')
    mode=_choice(raw.get('mode'),'mode',POLICIES)
    unit=_choice(raw.get('time_unit','seconds'),'time_unit',{'seconds','minutes'})
    factor=60 if unit=='minutes' else 1
    c={'schema_version':1,'name':_text(raw.get('name'),'name'),'mode':mode,'time_unit':'seconds','input_time_unit':unit}
    seeds=raw.get('seeds',[1,2,3,4,5])
    if not isinstance(seeds,list) or not seeds:raise ConfigError('seeds must be a nonempty integer list')
    c['seeds']=[_number(s,'seeds',integer=True) for s in seeds]
    if len(set(seeds))!=len(seeds):raise ConfigError('seeds must be unique')
    if not isinstance(raw.get('sources',[]),list):raise ConfigError('sources must be a list of paths')
    c['sources']=[_text(s,'sources') for s in raw.get('sources',[])]
    cl=_mapping(raw.get('cluster'),'cluster',{'nodes','network','cooling'})
    if not isinstance(cl.get('nodes'),list) or not cl['nodes']:raise ConfigError('cluster.nodes must be nonempty')
    nodes=[]
    for i,item in enumerate(cl['nodes']):
        where=f'cluster.nodes[{i}]'
        n=_mapping(item,where,{'id','type','gpus','memory_gb','speed','idle_watts','busy_watts'})
        n={'id':_text(n.get('id'),where+'.id'),'type':_text(n.get('type','generic'),where+'.type'),
           'gpus':_number(n.get('gpus'),where+'.gpus',positive=True,integer=True),
           'memory_gb':_number(n.get('memory_gb',80),where+'.memory_gb',positive=True),
           'speed':_number(n.get('speed',1),where+'.speed',positive=True),
           'idle_watts':_number(n.get('idle_watts',50),where+'.idle_watts'),
           'busy_watts':_number(n.get('busy_watts',300),where+'.busy_watts')}
        if n['busy_watts']<n['idle_watts']:raise ConfigError('busy_watts must be >= idle_watts')
        if n['id'] in {x['id'] for x in nodes}:raise ConfigError('Node IDs must be unique')
        nodes.append(n)
    net=_mapping(cl.get('network',{}),'cluster.network',{'inter_node_gbps','intra_node_gbps','latency_us','contention'})
    if not isinstance(net.get('contention',True),bool):raise ConfigError('network.contention must be boolean')
    net={'inter_node_gbps':_number(net.get('inter_node_gbps',100),'network.inter_node_gbps',positive=True),
         'intra_node_gbps':_number(net.get('intra_node_gbps',600),'network.intra_node_gbps',positive=True),
         'latency_us':_number(net.get('latency_us',5),'network.latency_us'),'contention':net.get('contention',True)}
    cool=_mapping(cl.get('cooling',{}),'cluster.cooling',{'pue','compute_factor'})
    cool={'pue':_number(cool.get('pue',1.2),'cooling.pue',minimum=1),
          'compute_factor':_number(cool.get('compute_factor',1),'cooling.compute_factor',positive=True,maximum=1)}
    c['cluster']={'nodes':nodes,'network':net,'cooling':cool}
    sim=_mapping(raw.get('simulation',{}),'simulation',{'horizon','target_utilization'})
    c['simulation']={'horizon':None if sim.get('horizon') is None else _number(sim['horizon'],'simulation.horizon',positive=True)*factor,
                     'target_utilization':_number(sim.get('target_utilization',.7),'simulation.target_utilization',maximum=1)}
    fields={'training':set(),'inference':{'prefill_tokens_per_second','decode_tokens_per_second','batch_overhead','max_batch_size','prefill_active_fraction','decode_active_fraction','model_memory_gb','slack_threshold'},'database':{'max_concurrent'}}
    model=_mapping(raw.get('model',{}),'model',fields[mode])
    c['model']={}
    if mode=='inference':
        for key,default in [('prefill_tokens_per_second',10000),('decode_tokens_per_second',1000)]:
            c['model'][key]=_number(model.get(key,default),'model.'+key,positive=True)
        for key,default in [('batch_overhead',.002),('slack_threshold',.02)]:
            c['model'][key]=_number(model.get(key,default/factor),'model.'+key)*factor
        for key,default in [('prefill_active_fraction',.9),('decode_active_fraction',.5)]:
            c['model'][key]=_number(model.get(key,default),'model.'+key,maximum=1)
        c['model']['max_batch_size']=_number(model.get('max_batch_size',8),'model.max_batch_size',positive=True,integer=True)
        c['model']['model_memory_gb']=_number(model.get('model_memory_gb',20),'model.model_memory_gb')
        if c['model']['model_memory_gb']>=min(n['memory_gb'] for n in nodes):raise ConfigError('Model must leave request memory on every inference GPU')
    elif mode=='database':
        c['model']['max_concurrent']=_number(model.get('max_concurrent',4),'model.max_concurrent',positive=True,integer=True)
    schedules=raw.get('schedulers')
    if not isinstance(schedules,list) or not schedules:raise ConfigError('schedulers must be a nonempty list')
    c['schedulers']=[]
    for i,item in enumerate(schedules):
        where=f'schedulers[{i}]'
        s=_mapping(item,where,{'name','label','placement','options'})
        name=_choice(s.get('name'),where+'.name',POLICIES[mode])
        label=_text(s.get('label',name),where+'.label')
        if label in {x['label'] for x in c['schedulers']}:raise ConfigError('Scheduler labels must be unique')
        if '/' in label or '\\' in label or label in {'.','..'}:raise ConfigError('Invalid scheduler label path')
        placement=_choice(s.get('placement','gavel_greedy' if name=='gavel_greedy' else 'pack'),where+'.placement',{'pack','spread','gavel_greedy'} if mode=='training' else {'pack'})
        if name=='gavel_greedy' and placement!='gavel_greedy':raise ConfigError('Gavel requires gavel_greedy placement')
        _mapping(s.get('options',{}),where+'.options',set())
        c['schedulers'].append({'name':name,'label':label,'placement':placement,'options':{}})
    w=_mapping(raw.get('workload'),'workload',{'generator','jobs','count','mean_interarrival','small_count','small_duration','large_duration','duration_quantum','large_gpu_choices','burst_size','burst_interval','active_fraction','memory_gb','communication_gb','collective_steps','duration','prompt_tokens','output_tokens','ttft_slo','tbt_slo','weighted_memory','compute_fraction','throughput_profiles','work'})
    if 'jobs' in w:
        if set(w)!={'jobs'}:raise ConfigError('Explicit jobs cannot be combined with generator settings')
        if 'seeds' not in raw:c['seeds']=[1]
        elif len(c['seeds'])!=1:raise ConfigError('A fixed trace must have exactly one seed; repeated seeds would duplicate observations')
        c['workload']={'jobs':_jobs(w['jobs'],mode,factor,nodes)}
    else:
        gen=_choice(w.get('generator'),'workload.generator',GENERATORS[mode])
        training={'duration_quantum','active_fraction','memory_gb','communication_gb','collective_steps'}
        specific={'small':training|{'small_duration'},'large':training|{'large_duration','large_gpu_choices'},
                  'mixed':training|{'small_count','small_duration','large_duration','large_gpu_choices'},
                  'bursty':training|{'small_count','small_duration','large_duration','large_gpu_choices','burst_size','burst_interval'},
                  'heterogeneous_training':{'work','throughput_profiles','active_fraction','memory_gb'},
                  'inference':{'prompt_tokens','output_tokens','memory_gb','ttft_slo','tbt_slo'},
                  'database':{'duration','duration_quantum','weighted_memory','compute_fraction','active_fraction'}}
        invalid=set(w)-{'generator','count','mean_interarrival'}-specific[gen]
        if invalid:raise ConfigError(f'Unsupported fields for {gen}: {sorted(invalid)}')
        count=_number(w.get('count',100),'workload.count',positive=True,integer=True)
        gap={'small':.94*60,'large':112.5*60,'mixed':28.83*60,'bursty':28.83*60,'heterogeneous_training':20,'inference':.05,'database':1}[gen]
        nw={'generator':gen,'count':count,'mean_interarrival':_number(w.get('mean_interarrival',gap/factor),'workload.mean_interarrival',positive=True)*factor}
        if mode=='training':
            nw['active_fraction']=_number(w.get('active_fraction',.9),'workload.active_fraction',maximum=1)
            nw['memory_gb']=_number(w.get('memory_gb',16),'workload.memory_gb')
            if gen=='heterogeneous_training':
                nw['work']=_range(w.get('work',[100,300]),'workload.work')
                profiles=w.get('throughput_profiles')
                if not isinstance(profiles,list) or not profiles:raise ConfigError('throughput_profiles must be a nonempty list')
                nw['throughput_profiles']=[_profile(p,'throughput_profiles',{n['type'] for n in nodes}) for p in profiles]
                for p in nw['throughput_profiles']:
                    if not any(n['type'] in p and n['memory_gb']>=nw['memory_gb'] for n in nodes):raise ConfigError('Throughput profile cannot fit any GPU')
            else:
                nw['communication_gb']=_number(w.get('communication_gb',0),'workload.communication_gb')
                nw['collective_steps']=_number(w.get('collective_steps',0),'workload.collective_steps',integer=True)
                nw['duration_quantum']=_number(w.get('duration_quantum',60/factor),'workload.duration_quantum',positive=True)*factor
                if gen in {'small','mixed','bursty'}:nw['small_duration']=_range(w.get('small_duration',[120/factor,600/factor]),'workload.small_duration',factor=factor)
                if gen in {'large','mixed','bursty'}:
                    nw['large_duration']=_range(w.get('large_duration',[3600/factor,10800/factor]),'workload.large_duration',factor=factor)
                    choices=w.get('large_gpu_choices',[4,8])
                    if not isinstance(choices,list) or not choices:raise ConfigError('large_gpu_choices must be a nonempty list')
                    nw['large_gpu_choices']=[_number(x,'large_gpu_choices',positive=True,integer=True) for x in choices]
                    if len(set(choices))!=len(choices):raise ConfigError('large_gpu_choices must be unique')
                if gen in {'mixed','bursty'}:nw['small_count']=_number(w.get('small_count',count*3//4),'workload.small_count',integer=True,maximum=count)
                if gen=='bursty':
                    nw['burst_size']=_number(w.get('burst_size',10),'workload.burst_size',positive=True,integer=True)
                    nw['burst_interval']=_number(w.get('burst_interval',288.3*60/factor),'workload.burst_interval',positive=True)*factor
                for key in ['small_duration','large_duration']:
                    if key in nw:_check_quantum(nw[key],nw['duration_quantum'],key)
            capacity=sum(n['gpus'] for n in nodes if n['memory_gb']>=nw['memory_gb'])
            if capacity<max(nw.get('large_gpu_choices',[1])):raise ConfigError('Generated jobs cannot fit GPU/memory capacity')
        elif mode=='inference':
            nw.update(prompt_tokens=_range(w.get('prompt_tokens',[32,512]),'workload.prompt_tokens',integer=True),
                      output_tokens=_range(w.get('output_tokens',[4,32]),'workload.output_tokens',integer=True),
                      memory_gb=_number(w.get('memory_gb',1),'workload.memory_gb',positive=True),
                      ttft_slo=_number(w.get('ttft_slo',.5/factor),'workload.ttft_slo',positive=True)*factor,
                      tbt_slo=_number(w.get('tbt_slo',.05/factor),'workload.tbt_slo',positive=True)*factor)
        else:
            nw.update(duration=_range(w.get('duration',[2/factor,10/factor]),'workload.duration',factor=factor),
                      duration_quantum=_number(w.get('duration_quantum',1/factor),'workload.duration_quantum',positive=True)*factor,
                      weighted_memory=_range(w.get('weighted_memory',[4,14]),'workload.weighted_memory'),
                      compute_fraction=_range(w.get('compute_fraction',[.2,.6]),'workload.compute_fraction',maximum=1),
                      active_fraction=_number(w.get('active_fraction',.9),'workload.active_fraction',maximum=1))
            _check_quantum(nw['duration'],nw['duration_quantum'],'duration')
            if nw['weighted_memory'][1]>max(n['memory_gb'] for n in nodes):raise ConfigError('Generated query memory cannot fit any GPU')
        c['workload']=nw
    w=c['workload']
    if mode=='training' and any(s['placement']=='gavel_greedy' for s in c['schedulers']):
        if ('jobs' in w and any(j['gpus']!=1 or 'throughput' not in j for j in w['jobs'])) or ('jobs' not in w and w['generator']!='heterogeneous_training'):
            raise ConfigError('Gavel requires one-GPU jobs with throughput profiles')
    if mode=='inference':
        available=max(n['memory_gb'] for n in nodes)-c['model']['model_memory_gb']
        request=max((j['memory_gb'] for j in w['jobs']),default=0) if 'jobs' in w else w['memory_gb']
        if request>available:raise ConfigError('Request KV budget cannot fit any GPU after model memory')
    return c


def _check_quantum(bounds,quantum,where):
    steps=(bounds[1]-bounds[0])/quantum
    if not math.isclose(steps,round(steps),abs_tol=1e-9):raise ConfigError(f'{where} must contain whole duration_quantum steps')


def load_yaml(path):
    """Duplicate-safe raw YAML mapping loader, also used for experiment suites."""
    path=Path(path).resolve()
    try:raw=yaml.load(path.read_text(encoding='utf-8'),Loader=_UniqueLoader)
    except (OSError,yaml.YAMLError) as exc:raise ConfigError(f'Cannot load {path}: {exc}') from exc
    if not isinstance(raw,dict):raise ConfigError(f'{path} must contain a YAML mapping')
    return raw


def load_config(path):
    path=Path(path).resolve()
    config=validate_config(load_yaml(path))
    config['_source_path']=str(path)
    return config
