import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys


PATH_ARGS = {'bank', 'output', 'support-addon', 'temperature-selection-receipt',
             'center-temperature-selection-receipt', 'ood-feature-map'}
VALUE_ARGS = PATH_ARGS | {'phase', 'method', 'device', 'epochs', 'variant',
    'train-view-count', 'materialize-max-bytes', 'batch-seed', 'augmentation-seed',
    'mc-seed', 'initialization-seed', 'text-seed', 'mc-samples',
    'prediction-batch-size', 'test-limit', 'posterior-limit', 'posterior-batch-size',
    'evaluation-name', 'temperature', 'temperature-condition', 'selection-predictor',
    'logical-batch'}
BOOL_ARGS = {'resume', 'diagnostic', 'include-calibration'}
ENV_PATHS = {'records_root': 'LAPLACE_RECORDS_ROOT',
             'execution_policy': 'LAPLACE_EXECUTION_POLICY',
             'imagenet_index': 'LAPLACE_IMAGENET_INDEX',
             'imagenet_transport': 'LAPLACE_IMAGENET_TRANSPORT'}


def read_config(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if data.get('schema') != 'LAPLACE_PORTABLE_RUN_V1':
        raise ValueError('Expected LAPLACE_PORTABLE_RUN_V1')
    unknown = set(data) - {'schema', 'arguments', 'paths', 'note'}
    if unknown:
        raise ValueError('Unknown config fields: ' + str(sorted(unknown)))
    args = data.get('arguments')
    if not isinstance(args, dict) or not {'phase', 'output', 'device'} <= set(args):
        raise ValueError('Explicit arguments.phase/output/device are required')
    unknown = set(args) - VALUE_ARGS - BOOL_ARGS - {'adapter-options', 'TS-aggregations'}
    if unknown:
        raise ValueError('Unknown runner arguments: ' + str(sorted(unknown)))
    if args['phase'] not in {'fit', 'posterior', 'evaluate', 'all', 'output_TS', 'support_temperature_select'}:
        raise ValueError('Unknown runner phase')
    if 'method' in args and args['method'] not in {'LP', 'TipA', 'TipA-f', 'CrossModal', 'TaskRes_regular', 'LP++', 'CLAP', 'BA', 'LA'}:
        raise ValueError('Unknown method')
    paths = data.get('paths', {})
    if not isinstance(paths, dict) or set(paths) - set(ENV_PATHS):
        raise ValueError('Unknown runtime path settings')

    def resolve(value):
        if not isinstance(value, str) or not value:
            raise ValueError('Paths must be nonempty strings')
        p = Path(value).expanduser()
        return str((p if p.is_absolute() else path.parent / p).resolve())

    argv = [sys.executable, '-B', '-m', 'revision_benchmark_v3.run_formal']
    for key, value in args.items():
        if key in BOOL_ARGS:
            if not isinstance(value, bool):
                raise ValueError(key + ' must be boolean')
            if value:
                argv.append('--' + key)
        elif key == 'adapter-options':
            if not isinstance(value, dict):
                raise ValueError('adapter-options must be an object')
            argv += ['--adapter-options', json.dumps(value, allow_nan=False)]
        elif key == 'TS-aggregations':
            if not isinstance(value, list) or not value or any(not isinstance(v, str) for v in value):
                raise ValueError('TS-aggregations must be a nonempty string list')
            argv += ['--TS-aggregations'] + value
        else:
            if value is None or isinstance(value, (bool, list, dict)):
                raise ValueError('Invalid scalar argument: ' + key)
            argv += ['--' + key, resolve(value) if key in PATH_ARGS else str(value)]
    env_paths = {ENV_PATHS[k]: resolve(v) for k, v in paths.items()}
    return dict(config=str(path), argv=argv, environment_paths=env_paths,
                working_directory=str(Path(__file__).resolve().parents[1]),
                scientific_arguments_unchanged=True)


def doctor():
    result = {'python': sys.version, 'dependencies': {}, 'weights_loaded': False,
              'note': 'This checks availability; it does not certify the historical GPU environment.'}
    for name, module in [('numpy', 'numpy'), ('torch', 'torch'), ('scipy', 'scipy'),
                         ('torchvision', 'torchvision'), ('psutil', 'psutil'),
                         ('pandas', 'pandas'), ('matplotlib', 'matplotlib'),
                         ('transformers', 'transformers'), ('sentencepiece', 'sentencepiece'),
                         ('clip', 'clip')]:
        found = importlib.util.find_spec(module) is not None
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        result['dependencies'][name] = {'available': found, 'version': version}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('doctor')
    for name in ('plan', 'run'):
        sub = commands.add_parser(name)
        sub.add_argument('--config', required=True)
        if name == 'run':
            sub.add_argument('--execute', action='store_true', help='Required to start a configured job')
    ev = commands.add_parser('evaluate-probabilities')
    ev.add_argument('--input', required=True, help='NPZ containing probabilities and integer labels')
    ev.add_argument('--output', required=True)
    smoke = commands.add_parser('smoke')
    smoke.add_argument('--output', required=True)
    summary = commands.add_parser('summarize')
    summary.add_argument('--input', required=True, help='Complete original raw_per_run.csv (10692 rows)')
    summary.add_argument('--output', required=True, help='New analysis output directory')
    args = parser.parse_args()
    if args.command == 'doctor':
        print(json.dumps(doctor(), indent=2))
    elif args.command in ('plan', 'run'):
        plan = read_config(args.config)
        print(json.dumps(plan, indent=2), flush=True)
        if args.command == 'run':
            if not args.execute:
                parser.error('run requires --execute; use plan for inspection only')
            environment = os.environ.copy()
            for key in ENV_PATHS.values():
                environment.pop(key, None)
            environment.update(plan['environment_paths'])
            # Shell is never involved, including for paths containing spaces.
            result = subprocess.run(plan['argv'], cwd=plan['working_directory'], env=environment)
            raise SystemExit(result.returncode)
    elif args.command == 'evaluate-probabilities':
        import numpy as np
        from revision_benchmark_v3.metrics import evaluate
        out = Path(args.output)
        if out.exists():
            raise FileExistsError('Refusing to overwrite: ' + str(out))
        with np.load(args.input, allow_pickle=False) as data:
            result = evaluate(data['probabilities'], data['labels'])
        with out.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    elif args.command == 'smoke':
        from .smoke import run
        print(json.dumps(run(args.output), indent=2))
    elif args.command == 'summarize':
        source = Path(args.input).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        target = Path(args.output).resolve()
        target.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source, target / 'raw_per_run.csv')
        script = Path(__file__).resolve().parents[1] / 'analysis/main_classification/compute_statistics.py'
        if not script.is_file():
            raise FileNotFoundError('Run the statistics entry from the full source checkout, not a source-less wheel')
        environment = os.environ.copy()
        environment['LAPLACE_ANALYSIS_DIR'] = str(target)
        result = subprocess.run([sys.executable, '-B', str(script), '--summary-only'], env=environment)
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
