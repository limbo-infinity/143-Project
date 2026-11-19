"""Seeded workload generation with paired attributes across arrival sweeps."""
from __future__ import annotations
import copy
import random


def _duration(rng,bounds,quantum):
    low,high=bounds
    return low+rng.randint(0,round((high-low)/quantum))*quantum


def generate_workload(config,seed):
    """Fresh job dictionaries; normalized times in seconds, no config mutation.

    Mixed and bursty share attributes and shuffle exactly. Arrivals have a
    separate RNG so offered-load sweeps do not alter job sizes or GPU demands.
    """
    if type(seed) is not int or seed<0:raise ValueError('seed must be a nonnegative integer')
    w=config['workload']
    if 'jobs' in w:return copy.deepcopy(w['jobs'])
    attributes=random.Random(seed)
    arrivals=random.Random(seed+104729)
    count,gen=w['count'],w['generator']
    jobs=[]
    if gen in {'small','large','mixed','bursty'}:
        classes=(['small']*count if gen=='small' else ['large']*count if gen=='large' else
                 ['small']*w['small_count']+['large']*(count-w['small_count']))
        for kind in classes:
            # Duration is wall time at this GPU count; never divide it by GPUs.
            gpus=1 if kind=='small' else attributes.choice(w['large_gpu_choices'])
            jobs.append({'duration':_duration(attributes,w[kind+'_duration'],w['duration_quantum']),
                         'gpus':gpus,'job_class':kind})
        if gen in {'mixed','bursty'}:attributes.shuffle(jobs)
        for job in jobs:
            job.update(active_fraction=w['active_fraction'],memory_gb=w['memory_gb'],
                       communication_gb=w['communication_gb'],collective_steps=w['collective_steps'],attained_service=0.0)
    elif gen=='heterogeneous_training':
        for _ in range(count):
            profile=copy.deepcopy(attributes.choice(w['throughput_profiles']))
            work=attributes.uniform(*w['work'])
            jobs.append({'gpus':1,'work':work,'throughput':profile,'duration':work/max(profile.values()),
                         'active_fraction':w['active_fraction'],'memory_gb':w['memory_gb'],
                         'communication_gb':0.0,'collective_steps':0,'attained_service':0.0,'job_class':'heterogeneous_training'})
    elif gen=='inference':
        for _ in range(count):
            jobs.append({'prompt_tokens':attributes.randint(*w['prompt_tokens']),
                         'output_tokens':attributes.randint(*w['output_tokens']),
                         'memory_gb':w['memory_gb'],'ttft_slo':w['ttft_slo'],'tbt_slo':w['tbt_slo']})
    elif gen=='database':
        for _ in range(count):
            jobs.append({'duration':_duration(attributes,w['duration'],w['duration_quantum']),
                         'weighted_memory':attributes.uniform(*w['weighted_memory']),
                         'compute_fraction':attributes.uniform(*w['compute_fraction']),
                         'active_fraction':w['active_fraction']})
    else:raise ValueError(f'Unknown generator {gen!r}')
    now=0.0
    for i,job in enumerate(jobs):
        if gen=='bursty':now=(i//w['burst_size'])*w['burst_interval']
        elif i:now+=arrivals.expovariate(1/w['mean_interarrival'])
        job['id']=f'job-{i:04d}'
        job['arrival_time']=now
    return jobs
