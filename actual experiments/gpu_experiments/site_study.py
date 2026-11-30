"""Convert supplied facility YAML into runnable controlled site comparisons.

Run from the active code directory:
python3 -m gpu_experiments.site_study studies/datacenters.yaml --output results/datacenters
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shlex
from statistics import mean, stdev

import yaml

from .config import load_yaml, validate_config
from .runner import run_experiment, write_csv, write_json


def build_cases(study_path):
    """Build raw simulator configs and explicit mapping evidence from YAML inputs."""
    study_path = Path(study_path).resolve()
    study = load_yaml(study_path)
    if study.get('schema_version') != 1:
        raise ValueError('Datacenter study requires schema_version 1')
    topology_path = (study_path.parent / study['topology']).resolve()
    hardware_path = (study_path.parent / study['hardware']).resolve()
    topology = load_yaml(topology_path)
    profiles = {p['gpu_model']: p for p in load_yaml(hardware_path)['gpu_profiles']}
    count = study['nodes_per_site']
    if type(count) is not int or count <= 0:
        raise ValueError('nodes_per_site must be a positive integer')
    cases, mappings = [], []
    for site in topology['sites']:
        if len(site['node_groups']) != 1:
            raise ValueError('This study requires one homogeneous node group per site')
        group = site['node_groups'][0]
        if count > group['total_nodes']:
            raise ValueError('Partition exceeds source site node inventory')
        hardware = profiles[group['gpu_model']]
        memory = hardware['memory']['capacity_gb']
        net = group['interconnect']
        peak_speed = hardware['compute_precision_pflops']['fp16'] / profiles['Ascend_910B']['compute_precision_pflops']['fp16']
        mappings.append({
            'site_id': site['site_id'], 'site_name': site['name'],
            'gpu_model': group['gpu_model'], 'source_nodes': group['total_nodes'],
            'source_total_gpus': group['total_nodes'] * group['gpus_per_node'],
            'simulated_nodes': count, 'simulated_gpus': count * group['gpus_per_node'],
            'memory_gb_per_gpu': memory, 'inter_node_gbps': net['inter_node_bandwidth_gbps'],
            'intra_node_gbps': net['intra_node_bandwidth_gbps'], 'latency_us': net['latency_us'],
            'fp16_peak_proxy_speed': peak_speed,
            'source_cooling_architecture': site['power_and_cooling']['cooling_architecture'],
            'source_power_capacity_mw': site['power_and_cooling']['total_power_mw'],
        })
        for speed_model in study['speed_models']:
            if speed_model not in {'equal_compute', 'fp16_peak_proxy'}:
                raise ValueError(f'Unsupported speed model {speed_model}')
            scenarios = study['scenarios'] if speed_model == 'equal_compute' else ['network']
            for scenario in scenarios:
                speed = 1 if speed_model == 'equal_compute' else peak_speed
                name = f"{site['site_id']}__{scenario}__{speed_model}"
                cluster = {
                    'nodes': [dict(id=f"{site['site_id']}-{i:03d}", type=group['gpu_model'],
                                   gpus=group['gpus_per_node'], memory_gb=memory, speed=speed,
                                   idle_watts=study['idle_watts'],
                                   busy_watts=hardware['thermal_limits']['max_tdp_watts'])
                              for i in range(count)],
                    'network': dict(inter_node_gbps=net['inter_node_bandwidth_gbps'],
                                    intra_node_gbps=net['intra_node_bandwidth_gbps'],
                                    latency_us=net['latency_us'], contention=True),
                    'cooling': dict(pue=study['pue'], compute_factor=1),
                }
                config = dict(schema_version=1, name=name, seeds=study['seeds'],
                              time_unit='seconds', cluster=cluster,
                              simulation=dict(horizon=None, target_utilization=study['target_utilization']))
                if scenario in {'small', 'large', 'mixed', 'bursty', 'network'}:
                    settings = study['training']
                    generator = 'bursty' if scenario == 'network' else scenario
                    workload = dict(generator=generator, count=settings['count'],
                                    duration_quantum=60, active_fraction=study['active_fraction'],
                                    memory_gb=settings['memory_gb'], communication_gb=0, collective_steps=0)
                    if generator in {'small', 'mixed', 'bursty'}:
                        workload['small_duration'] = [v * 60 for v in settings['small_duration_minutes']]
                    if generator in {'large', 'mixed', 'bursty'}:
                        workload['large_duration'] = [v * 60 for v in settings['large_duration_minutes']]
                        workload['large_gpu_choices'] = settings['large_gpu_choices']
                    if generator in {'mixed', 'bursty'}:
                        workload['small_count'] = settings['small_count']
                    if generator == 'bursty':
                        workload.update(burst_size=settings['burst_size'],
                                        burst_interval=settings['burst_interval_minutes'] * 60)
                    else:
                        workload['mean_interarrival'] = settings[f'{generator}_gap_minutes'] * 60
                    if scenario == 'network':
                        workload.update(communication_gb=settings['communication_gb'],
                                        collective_steps=settings['collective_steps'])
                    schedulers = [dict(name=n, placement='pack') for n in
                                  ['fifo', 'sjf', 'easy_backfill', 'tiresias_las']]
                    if scenario == 'network':
                        schedulers.append(dict(name='easy_backfill', label='easy_backfill_spread', placement='spread'))
                    config.update(mode='training', workload=workload, schedulers=schedulers, model={})
                elif scenario == 'inference':
                    settings = study['inference']
                    config.update(mode='inference', workload=dict(
                        generator='inference', count=settings['count'],
                        mean_interarrival=settings['mean_interarrival_seconds'], prompt_tokens=[32, 512],
                        output_tokens=[4, 32], memory_gb=settings['request_memory_gb'], ttft_slo=.5, tbt_slo=.05),
                        model=dict(prefill_tokens_per_second=settings['prefill_tokens_per_second'],
                                   decode_tokens_per_second=settings['decode_tokens_per_second'],
                                   batch_overhead=settings['batch_overhead_seconds'], max_batch_size=settings['max_batch_size'],
                                   prefill_active_fraction=.85, decode_active_fraction=.45,
                                   model_memory_gb=settings['model_memory_gb'], slack_threshold=.02),
                        schedulers=[dict(name=n) for n in ['fifo', 'rad', 'slai']])
                elif scenario == 'database':
                    settings = study['database']
                    config.update(mode='database', workload=dict(
                        generator='database', count=settings['count'],
                        mean_interarrival=settings['mean_interarrival_seconds'], duration=[2, 10], duration_quantum=1,
                        weighted_memory=settings['weighted_memory_gb'], compute_fraction=[.2, .6], active_fraction=.85),
                        model=dict(max_concurrent=settings['max_concurrent']),
                        schedulers=[dict(name=n) for n in ['fifo', 'multiqx']])
                else:
                    raise ValueError(f'Unsupported site scenario {scenario}')
                validate_config(config)
                cases.append(dict(site_id=site['site_id'], site_name=site['name'], scenario=scenario,
                                  speed_model=speed_model, config=config))
    return study, cases, mappings, [topology_path, hardware_path, study_path]


def run(study_path, output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Choose a new or empty output directory: {output}')
    study, cases, mappings, sources = build_cases(study_path)
    if not cases:
        raise ValueError('Datacenter study must produce at least one case')
    inputs = output / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    write_json(output / 'site_mapping.json', mappings)
    all_rows = []
    for index, case in enumerate(cases, 1):
        config = deepcopy(case['config'])
        config['sources'] = [os.path.relpath(p, inputs) for p in sources]
        path = inputs / f"{config['name']}.yaml"
        header = '# Derived site partition. Sources and modeling choices are recorded in site_mapping.json and docs/DATACENTER_STUDY.md.\n'
        path.write_text(header + yaml.safe_dump(config, sort_keys=False))
        rows = run_experiment(path, output / 'runs' / config['name'])
        for row in rows:
            row.update(site_id=case['site_id'], site_name=case['site_name'],
                       scenario=case['scenario'], speed_model=case['speed_model'])
        all_rows.extend(rows)
        print(f"[{index}/{len(cases)}] {config['name']}: {len(rows)} runs", flush=True)
        write_csv(output / 'summary.csv', all_rows)
    summarize_results(all_rows, output, study=study, mappings=mappings, study_path=sources[-1])
    return all_rows


def summarize_results(rows, output, *, study, mappings, study_path):
    keys = list(dict.fromkeys((r['scenario'], r['speed_model'], r['site_id'], r['scheduler']) for r in rows))
    selected = ['utilization', 'effective_utilization', 'p95_turnaround_seconds', 'mean_queue_wait_seconds',
                'throughput_per_second', 'duration_seconds', 'energy_kwh', 'mean_ttft_seconds',
                'output_token_throughput_per_second', 'inter_token_slo_miss_fraction']
    table = []
    for scenario, speed_model, site, policy in keys:
        group = [r for r in rows if (r['scenario'], r['speed_model'], r['site_id'], r['scheduler']) ==
                 (scenario, speed_model, site, policy)]
        item = dict(scenario=scenario, speed_model=speed_model, site_id=site, scheduler=policy, seeds=len(group))
        for metric in selected:
            values = [r[metric] for r in group if isinstance(r.get(metric), (float, int))]
            item[metric] = mean(values) if values else None
            item[metric + '_sample_sd'] = stdev(values) if len(values) > 1 else None
        item['runs_meeting_effective_target'] = sum(r['effective_utilization_target_met'] for r in group)
        table.append(item)
    write_csv(output / 'site_comparison.csv', table)
    paired = []
    reference = {(r['scenario'], r['speed_model'], r['scheduler'], r['seed']): r
                 for r in rows if r['site_id'] == 'site-b-hohhot'}
    for row in rows:
        if row['site_id'] != 'site-a-reno':
            continue
        baseline = reference[(row['scenario'], row['speed_model'], row['scheduler'], row['seed'])]
        for metric in selected:
            value, base = row.get(metric), baseline.get(metric)
            if isinstance(value, (float, int)) and isinstance(base, (float, int)):
                paired.append(dict(scenario=row['scenario'], speed_model=row['speed_model'],
                                   scheduler=row['scheduler'], seed=row['seed'], metric=metric,
                                   reno_minus_hohhot=value-base))
    write_csv(output / 'site_paired_differences.csv', paired)
    # Verify paired workload identity across both sites and both speed assumptions.
    workload_hashes = {}
    for folder in (output / 'runs').iterdir():
        meta = next(r for r in rows if r['experiment'] == folder.name)
        for path in folder.glob('seed_*/workload.json'):
            content = json.loads(path.read_text())
            digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
            key = meta['scenario'], path.parent.name
            if key in workload_hashes and workload_hashes[key] != digest:
                raise RuntimeError(f'Unpaired site workloads for {key}')
            workload_hashes[key] = digest
    for row in rows:
        if not 0 <= row['effective_utilization'] <= row['utilization'] + 1e-12 <= 1 + 1e-12:
            raise RuntimeError('Utilization bounds failed')
        if row['unfinished_jobs']:
            raise RuntimeError('Drain run left unfinished jobs')
    target_percent = 100 * study['target_utilization']
    seed_count = len(study['seeds'])
    write_report(table, output, study=study, mappings=mappings, study_path=study_path,
                 run_count=len(rows), target_percent=target_percent, seed_count=seed_count)
    plot_results(table, output, mappings=mappings, target_percent=target_percent, seed_count=seed_count)


def write_report(table, output, *, study, mappings, study_path, run_count, target_percent, seed_count):
    seed_label = 'seed' if seed_count == 1 else 'seeds'
    lines = ['# Site A and Site B simulation results', '',
             f'{seed_count} paired {seed_label} per policy. These results describe synthetic workloads '
             'on the simulated site partitions.', '',
             '| Site | Simulated nodes | Simulated GPUs | Source GPUs |',
             '|---|---:|---:|---:|']
    for site in mappings:
        lines.append(f"| {site['site_id']} | {site['simulated_nodes']:,} | "
                     f"{site['simulated_gpus']:,} | {site['source_total_gpus']:,} |")
    if any(item['speed_model'] == 'equal_compute' for item in table):
        lines.extend(['', 'The equal-compute comparison holds compute speed constant and uses each '
                      'profile’s memory and network parameters.'])
    lines.extend(['', f'| Scenario | Speed model | Site | Policy | Allocation | Effective | p95 turnaround (s) | '
                  f'{target_percent:.12g}% effective target runs |',
                  '|---|---|---|---|---:|---:|---:|---:|'])
    for item in table:
        lines.append(f"| {item['scenario']} | {item['speed_model']} | {item['site_id']} | {item['scheduler']} | "
                     f"{item['utilization']:.2%} | {item['effective_utilization']:.2%} | "
                     f"{item['p95_turnaround_seconds']:.3f} | {item['runs_meeting_effective_target']}/{item['seeds']} |")
    lines.extend(['', f'Verified {run_count} completed runs with paired inputs and bounded GPU accounting.'])
    if any(item['speed_model'] == 'fp16_peak_proxy' for item in table):
        multipliers = ', '.join(f"{site['site_id']} {site['fp16_peak_proxy_speed']:.6g}×" for site in mappings)
        lines.extend(['', f'The FP16 peak-proxy sensitivity applies hypothetical speed multipliers '
                      f'derived from the supplied FP16 peaks ({multipliers}). These speeds require '
                      'application calibration.'])
    package_root = Path(__file__).resolve().parents[1]
    if study_path.is_relative_to(package_root):
        study_path = study_path.relative_to(package_root)
    lines.extend(['', f"Power uses supplied maximum TDP, assumed {study['idle_watts']:g} W idle/GPU "
                  f"and common PUE {study['pue']:g}. "
                  'Thermal thresholds, rack limits, site power caps and detailed fabric topology are recorded '
                  'as source metadata and have no dynamic model in these runs.', '',
                  'Run again from the active simulator directory:', '', '```bash',
                  f'python3 -m gpu_experiments.site_study {shlex.quote(str(study_path))} --output results/datacenters_new',
                  '```', ''])
    (output / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')


def plot_results(table, output, *, mappings, target_percent, seed_count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    speed_models = {r['speed_model'] for r in table}
    speed_model = 'equal_compute' if 'equal_compute' in speed_models else 'fp16_peak_proxy'
    chart_rows = [r for r in table if r['speed_model'] == speed_model]
    scenarios = list(dict.fromkeys(r['scenario'] for r in chart_rows))
    columns = min(len(scenarios), 4)
    grid_rows = (len(scenarios) + columns - 1) // columns
    fig, axes = plt.subplots(grid_rows, columns, figsize=(max(5.5, 4.25 * columns), 3.6 * grid_rows + .8),
                             squeeze=False, layout='constrained')
    width = .76 / len(mappings)
    for ax, scenario in zip(axes.flat, scenarios):
        subset = [r for r in chart_rows if r['scenario'] == scenario]
        policies = list(dict.fromkeys(r['scheduler'] for r in subset))
        utilization = {(r['site_id'], r['scheduler']): 100 * r['effective_utilization'] for r in subset}
        ax.set_prop_cycle(color=['#137e80', '#ce793f'])
        for index, site in enumerate(mappings):
            site_id = site['site_id']
            offset = width * (index - (len(mappings) - 1) / 2)
            ax.bar([i + offset for i in range(len(policies))], [utilization[site_id, p] for p in policies],
                   width=width, label=site_id)
        ax.axhline(target_percent, color='gray', linestyle='--', linewidth=1, label=f'{target_percent:.12g}% target')
        ax.set(title=scenario, ylim=(0, 100), ylabel='Effective utilization (%)')
        ax.set_xticks(range(len(policies)), policies, rotation=35, ha='right', fontsize=7)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes.flat[len(scenarios):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels), fontsize=8)
    partitions = ' · '.join(f"{site['site_id']}: {site['simulated_gpus']:,} GPUs" for site in mappings)
    seeds = '1 seed' if seed_count == 1 else f'{seed_count} seeds'
    fig.suptitle(f'Effective utilization · {speed_model.replace("_", " ")}\n{partitions} · {seeds}')
    fig.savefig(output / 'site_comparison.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows = run(args.study, args.output)
    print(f'Completed {len(rows)} site-policy-seed runs. Results: {args.output.resolve()}')


if __name__ == '__main__':
    main()
