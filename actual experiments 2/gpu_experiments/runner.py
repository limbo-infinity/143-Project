"""Paired experiments, provenance snapshots, tabular output, and optional figures."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from copy import deepcopy
from pathlib import Path
from statistics import mean, stdev

import yaml

from . import __version__
from .config import load_config
from .workloads import generate_workload


def _safe_name(name):
    value = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(name)).strip('._')
    if not value:
        raise ValueError(f'Invalid output name: {name!r}')
    return value


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(obj):
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True)+'\n')


def write_csv(path, rows):
    if not rows:
        Path(path).write_text('')
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: canonical_json(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def simulate(config, jobs, scheduler):
    if config['mode'] == 'training':
        from .training import simulate as engine
    elif config['mode'] == 'inference':
        from .inference import simulate as engine
    elif config['mode'] == 'database':
        from .database import simulate as engine
    else:
        raise ValueError(f"Unsupported mode: {config['mode']}")
    return engine(deepcopy(config), deepcopy(jobs), deepcopy(scheduler))


def aggregate(rows):
    """Descriptive across-seed variability; no spurious one-seed confidence interval."""
    output = []
    for policy in dict.fromkeys(row['scheduler'] for row in rows):
        group = [row for row in rows if row['scheduler'] == policy]
        for metric in group[0]:
            values = [r[metric] for r in group if isinstance(r.get(metric), (int, float)) and not isinstance(r[metric], bool)]
            if not values or metric == 'seed':
                continue
            output.append({'scheduler': policy, 'metric': metric, 'n': len(values),
                           'mean': mean(values), 'sample_std': stdev(values) if len(values)>1 else None,
                           'min': min(values), 'max': max(values)})
    return output


def paired_differences(rows):
    labels = list(dict.fromkeys(r['scheduler'] for r in rows))
    if not labels:
        return []
    baseline = labels[0]
    refs = {r['seed']: r for r in rows if r['scheduler'] == baseline}
    output = []
    selected = ['utilization', 'effective_utilization', 'mean_queue_wait_seconds',
                'p95_queue_wait_seconds', 'mean_turnaround_seconds', 'p95_turnaround_seconds',
                'throughput_per_second', 'unfinished_jobs', 'energy_kwh',
                'mean_ttft_seconds', 'p95_ttft_seconds', 'token_throughput_per_second']
    for row in rows:
        if row['scheduler'] == baseline:
            continue
        other = refs[row['seed']]
        for metric in selected:
            value, reference = row.get(metric), other.get(metric)
            if isinstance(value, (int,float)) and isinstance(reference, (int,float)):
                output.append({'seed': row['seed'], 'scheduler': row['scheduler'], 'baseline': baseline,
                               'metric': metric, 'difference': value-reference})
    return output


def _source_snapshots(config_path, config, output):
    sources = []
    folder = output/'sources'
    folder.mkdir()
    for i, item in enumerate(config.get('sources', [])):
        source = (config_path.parent/item).resolve()
        if not source.is_file():
            raise ValueError(f'Source document does not exist: {source}')
        copied = f'{i:02d}_{source.name}'
        shutil.copy2(source, folder/copied)
        sources.append({'configured_path': item, 'snapshot': f'sources/{copied}',
                        'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    return sources


def run_experiment(config_path, output, *, plot=False, config_override=None):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = load_config(config_path) if config_override is None else deepcopy(config_override)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output folder is nonempty; choose a new folder: {output}')
    # Validate output labels and all workload generations before writing results.
    labels = [_safe_name(s.get('label', s['name'])) for s in config['schedulers']]
    if len(labels) != len(set(labels)):
        raise ValueError('Scheduler labels collide as output directory names')
    workloads = {seed: generate_workload(config, seed) for seed in config['seeds']}
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output/'input.yaml')
    source_records = _source_snapshots(config_path, config, output)
    write_json(output/'resolved_config.json', config)
    yaml_config = deepcopy(config)
    # Re-runnable normalized YAML points at the copied source snapshots.
    yaml_config['time_unit'] = 'seconds'
    yaml_config.pop('input_time_unit', None)
    yaml_config.pop('_source_path', None)
    yaml_config['sources'] = [item['snapshot'] for item in source_records]
    (output/'resolved_config.yaml').write_text(yaml.safe_dump(yaml_config, sort_keys=False))
    rows = []
    for seed, jobs in workloads.items():
        seed_dir = output/f'seed_{seed}'
        seed_dir.mkdir()
        write_json(seed_dir/'workload.json', jobs)
        write_csv(seed_dir/'workload.csv', jobs)
        job_hash = digest(jobs)
        for scheduler, label in zip(config['schedulers'], labels):
            result = simulate(config, jobs, scheduler)
            path = seed_dir/label
            path.mkdir()
            write_json(path/'metrics.json', result['metrics'])
            for key, value in result.items():
                if isinstance(value, list):
                    write_csv(path/f'{key}.csv', value)
            write_json(path/'manifest.json', {
                'simulator_version': __version__, 'mode': config['mode'], 'seed': seed,
                'scheduler': scheduler, 'workload_sha256': job_hash, 'config_sha256': digest(config),
                'sources': source_records, 'time_unit': 'seconds',
                'synthetic': True, 'model': config.get('model', {}),
            })
            rows.append({'experiment': config['name'], 'mode': config['mode'], 'seed': seed,
                         'scheduler': scheduler.get('label', scheduler['name']), **result['metrics']})
    write_csv(output/'summary.csv', rows)
    write_csv(output/'aggregated.csv', aggregate(rows))
    write_csv(output/'paired_differences.csv', paired_differences(rows))
    write_json(output/'experiment.json', {'version': __version__, 'configuration': config,
                                         'sources': source_records, 'runs': len(rows)})
    if plot:
        plot_summary(rows, output/'comparison.png', config['name'], config['simulation']['target_utilization'])
    return rows


def plot_summary(rows, path, title, target):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError('Plotting needs matplotlib; install requirements.txt or omit --plot') from exc
    labels = list(dict.fromkeys(r['scheduler'] for r in rows))
    groups = [[r for r in rows if r['scheduler'] == label] for label in labels]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout='constrained')
    pos = list(range(len(labels)))
    for metric, shift, color, legend in [('utilization', -.18, '#809ca8', 'Allocated'), ('effective_utilization', .18, '#137e80', 'Effective')]:
        values = [mean(r[metric] for r in g)*100 for g in groups]
        errors = [stdev(r[metric] for r in g)*100 if len(g)>1 else 0 for g in groups]
        axes[0].bar([x+shift for x in pos], values, width=.36, yerr=errors, capsize=3, color=color, label=legend)
    axes[0].axhline(100*target, color='#b55d35', linestyle='--', linewidth=1, label=f'{target:.0%} target')
    axes[0].set(ylabel='GPU-time utilization (%)', ylim=(0, 105))
    axes[0].legend(fontsize=8)
    for ax, metric, ylabel in [(axes[1], 'p95_queue_wait_seconds', 'p95 queue wait (s)'),
                               (axes[2], 'p95_turnaround_seconds', 'p95 turnaround (s)')]:
        values = [mean(r[metric] for r in g if r[metric] is not None) if any(r[metric] is not None for r in g) else 0 for g in groups]
        ax.bar(pos, values, color='#137e80')
        ax.set(ylabel=ylabel)
    for ax in axes:
        ax.set_xticks(pos, labels, rotation=25, ha='right', fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(f'{title} · synthetic workloads', fontsize=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_suite(path, output, *, plot=False):
    from .config import validate_config
    path, output = Path(path).resolve(), Path(output).resolve()
    # Suite YAML is a small declarative list of configs plus recursive overrides.
    # Reuse the same duplicate-safe loader as normal inputs when exposed.
    from .config import load_yaml
    suite = load_yaml(path)
    if set(suite) - {'schema_version', 'name', 'experiments'} or suite.get('schema_version') != 1:
        raise ValueError('Suite requires schema_version: 1, name, experiments')
    cases = suite.get('experiments')
    if not isinstance(cases, list) or not cases:
        raise ValueError('Suite experiments must be a nonempty list')
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Output folder is nonempty: {output}')
    planned, seen = [], set()
    for case in cases:
        if not isinstance(case, dict) or set(case) - {'name','config','overrides'} or 'config' not in case or 'name' not in case:
            raise ValueError('Each suite case requires name, config, and optional overrides')
        name = _safe_name(case['name'])
        if name in seen:
            raise ValueError(f'Duplicate suite experiment name: {name}')
        seen.add(name)
        cfg_path = (path.parent/case['config']).resolve()
        raw = load_yaml(cfg_path)
        def merge(base, overrides):
            for key, value in overrides.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    merge(base[key], value)
                else:
                    base[key] = deepcopy(value)
        overrides = case.get('overrides', {})
        if not isinstance(overrides, dict):
            raise ValueError('Suite overrides must be a mapping')
        merge(raw, overrides)
        raw['name'] = case['name']
        planned.append((name, cfg_path, validate_config(raw)))
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, output/'suite.input.yaml')
    all_rows = []
    for name, cfg_path, config in planned:
        all_rows.extend(run_experiment(cfg_path, output/name, plot=plot, config_override=config))
    write_csv(output/'summary.csv', all_rows)
    return all_rows
