"""Command line entry point: python3 -m gpu_experiments."""
import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description='YAML-driven GPU scheduling experiments (no GPU hardware required).')
    commands = parser.add_subparsers(dest='command', required=True)
    for action in ['run', 'suite', 'validate']:
        command = commands.add_parser(action)
        command.add_argument('config', type=Path)
        if action != 'validate':
            command.add_argument('--output', type=Path, required=True, help='New or empty output directory')
            command.add_argument('--plot', action='store_true', help='Save comparison.png (requires matplotlib)')
    args = parser.parse_args(argv)
    try:
        from .config import load_config
        from .workloads import generate_workload
        if args.command == 'validate':
            cfg = load_config(args.config)
            for seed in cfg['seeds']:
                generate_workload(cfg, seed)
            print(f"Valid: {cfg['name']} ({cfg['mode']}, {len(cfg['seeds'])} seeds, {len(cfg['schedulers'])} policies)")
            return 0
        from .runner import run_experiment, run_suite
        run = run_experiment if args.command == 'run' else run_suite
        rows = run(args.config, args.output, plot=args.plot)
        print(f'Completed {len(rows)} runs. Results: {args.output.resolve()}')
        print('Per-run metrics: summary.csv; detailed event and job tables in seed folders.')
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
