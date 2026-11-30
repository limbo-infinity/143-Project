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
    summarize_results(all_rows, output)
    return all_rows


def summarize_results(rows, output):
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
    lines = ['# Site A and Site B simulation results', '',
             'Five paired seeds per policy. Each site uses a four-node, 32-GPU partition from the supplied YAML. '
             'The source inventories are 1,024 GPUs for Reno and 20,000 for Hohhot. '
             'These results describe synthetic partition workloads. The default equal-compute comparison '
             'holds compute speed constant and uses each profile\'s memory and network parameters.', '',
             '| Scenario | Speed model | Site | Policy | Allocation | Effective | p95 turnaround (s) | 70% target runs |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for item in table:
        lines.append(f"| {item['scenario']} | {item['speed_model']} | {item['site_id']} | {item['scheduler']} | "
                     f"{item['utilization']:.2%} | {item['effective_utilization']:.2%} | "
                     f"{item['p95_turnaround_seconds']:.3f} | {item['runs_meeting_effective_target']}/5 |")
    lines.extend(['', f"Verified {len(rows)} completed runs with paired inputs and bounded GPU accounting.", '',
                  'The FP16 peak-proxy sensitivity uses the supplied 5.0/0.376 speed ratio for B200. '
                  'Peak specifications supply a hypothetical speed multiplier and require application calibration. '
                  'Power uses supplied maximum TDP, assumed 50 W idle/GPU and common PUE 1.2. '
                  'Thermal thresholds, rack limits, site power caps and detailed fabric topology are recorded '
                  'as source metadata and have no dynamic model in these runs.', '',
                  'Run again from the active simulator directory:', '', '```bash',
                  'python3 -m gpu_experiments.site_study studies/datacenters.yaml --output results/datacenters_new',
                  '```', ''])
    (output / 'RESULTS.md').write_text('\n'.join(lines))
    plot_results(table, output)


def plot_results(table, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scenarios = ['small', 'large', 'mixed', 'bursty', 'network', 'inference', 'database']
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout='constrained')
    for ax, scenario in zip(axes.flat, scenarios):
        subset = [r for r in table if r['scenario'] == scenario and r['speed_model'] == 'equal_compute']
        policies = list(dict.fromkeys(r['scheduler'] for r in subset))
        for site, offset, color in [('site-a-reno', -.19, '#137e80'), ('site-b-hohhot', .19, '#ce793f')]:
            values = [next(r['effective_utilization'] for r in subset if r['site_id'] == site and r['scheduler'] == p)*100 for p in policies]
            ax.bar([i+offset for i in range(len(policies))], values, width=.38, color=color, label=site)
        ax.axhline(70, color='gray', linestyle='--', linewidth=1)
        ax.set(title=scenario, ylim=(0, 100), ylabel='Effective utilization (%)')
        ax.set_xticks(range(len(policies)), policies, rotation=35, ha='right', fontsize=7)
        ax.spines[['top', 'right']].set_visible(False)
    axes.flat[-1].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc='center')
    fig.suptitle('Reno and Hohhot · 32-GPU partitions · equal compute speed · five-seed means')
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
