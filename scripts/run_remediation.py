"""Frozen R3 equal-budget data-replacement controls and paired recovery tests."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tool_calling_lab.evaluation import evaluator_version
from tool_calling_lab.io import read_jsonl, sha256
from tool_calling_lab.runtime import campaign_remaining_hours, execution_source_hashes

SPEC_PATH = Path('configs/remediation_campaign.json')


def planned_runs(spec, root):
    models = []
    trains = []
    for method in spec['methods']:
        for seed in spec['training_seeds']:
            label = f'R3-{method}-train{seed}'
            adapter_id = f'E1-seed{seed}' if method == 'original' else label
            models.append(dict(label=label, method=method, seed=seed,
                               strategy='random' if method == 'original' else method,
                               adapter=str(root / 'runs' / adapter_id / 'adapter')))
            if method != 'original':
                trains.append(dict(run_id=label, kind='train', protocol='legacy', split='dev',
                                   selection_seed=spec['selection_seed'], seed=seed, strategy=method,
                                   adapter=None, manifest=spec['evaluation_manifest']))
    def evaluations(split, base=True, adapted=True):
        items = []
        if base:
            for protocol in spec['base_protocols']:
                items.append(dict(run_id=f'R3-base-{protocol}-{split}', kind='eval', protocol=protocol,
                                  split=split, selection_seed=spec['selection_seed'], seed=42,
                                  strategy='random', adapter=None, manifest=spec['evaluation_manifest']))
        if adapted:
            for model in models:
                items.append(dict(run_id=f"{model['label']}-{split}", kind='eval', protocol=spec['adapter_protocol'],
                                  split=split, selection_seed=spec['selection_seed'], seed=model['seed'],
                                  strategy=model['strategy'], adapter=model['adapter'], manifest=spec['evaluation_manifest']))
        return items
    runs = evaluations('dev', adapted=False) + trains + evaluations('dev', base=False)
    for split in spec['splits']:
        if split != 'dev':
            runs.extend(evaluations(split))
    return runs, models


def validate_inputs(spec, models):
    required = {spec['model_config'], spec['original_training_manifest'], spec['evaluation_manifest']}
    if set(spec['frozen_inputs']) != required:
        raise ValueError('Campaign input hashes are not fully frozen')
    for path, digest in spec['frozen_inputs'].items():
        if sha256(path) != digest:
            raise ValueError(f'Frozen input changed: {path}')
    for path in (spec['original_training_manifest'], spec['evaluation_manifest']):
        manifest = json.loads(Path(path).read_text())
        for item in manifest['files'].values():
            if sha256(item['path']) != item['sha256']:
                raise ValueError('Frozen dataset changed')
    committed = json.loads(subprocess.check_output(
        ['git', 'show', spec['historical_checkpoint_commit'] + ':artifacts/manifests/runs.json'], text=True))
    index = {r['run_id']: r for r in committed['runs']}
    for model in models:
        if model['method'] != 'original':
            continue
        directory = Path(model['adapter']).parent
        record = json.loads((directory / 'run.json').read_text())
        expected = dict(kind='train', status='completed', strategy='random', seed=model['seed'],
                        config_sha256=sha256(spec['model_config']),
                        manifest_sha256=sha256(spec['original_training_manifest']))
        if any(record.get(k) != v for k, v in expected.items()):
            raise ValueError('Historical original-model provenance differs')
        for item in index[record['run_id']]['files']:
            if sha256(directory / item['relative_path']) != item['sha256']:
                raise ValueError('Historical original-model output changed')
        selected = json.loads((directory / 'selection.json').read_text())
        if selected['seed'] != spec['selection_seed']:
            raise ValueError('Historical selection seed differs')


def expected_record(run, spec):
    expected = {**run, 'manifest': str(Path(run['manifest']).resolve()), 'limit_tasks': None,
                'config_sha256': sha256(spec['model_config']), 'manifest_sha256': sha256(run['manifest']),
                'execution_source_sha256': execution_source_hashes(),
                'campaign': {'name': spec['campaign'], 'path': str(SPEC_PATH.resolve()), 'sha256': sha256(SPEC_PATH)}}
    if run['adapter']:
        expected['adapter_sha256'] = {name: sha256(Path(run['adapter']) / name)
                                      for name in ('adapter_config.json', 'adapter_model.safetensors')}
    return expected


def verify_completed(directory, run, spec):
    record = json.loads((directory / 'run.json').read_text())
    if record['status'] != 'completed' or any(record.get(k) != v for k, v in expected_record(run, spec).items()):
        raise ValueError(f"Existing run failed or inputs differ: {run['run_id']}")
    if not record.get('output_sha256'):
        raise ValueError('Missing completed output checksums')
    for relative, digest in record['output_sha256'].items():
        if sha256(directory / relative) != digest:
            raise ValueError(f'Completed output changed: {relative}')
    metrics = json.loads((directory / 'metrics.json').read_text())
    if run['kind'] == 'train':
        if not metrics.get('save_reload_verified'):
            raise ValueError('Saved adapter reload was not verified')
    else:
        manifest = json.loads(Path(run['manifest']).read_text())
        tasks = read_jsonl(manifest['files'][run['split']]['path'])
        if metrics['evaluator_version'] != evaluator_version(tasks):
            raise ValueError('Evaluator version changed')
        if sha256(directory / 'trajectories.jsonl') != metrics['trajectories_sha256']:
            raise ValueError('Evaluation trajectories changed')
        rows = read_jsonl(directory / 'trajectories.jsonl')
        if len(rows) != len(tasks) or {r['task_id'] for r in rows} != {t['id'] for t in tasks}:
            raise ValueError('Evaluation task coverage differs')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    spec = json.loads(SPEC_PATH.read_text())
    root = Path(json.loads(Path('configs/budget.json').read_text())['artifact_root']).expanduser()
    entries = json.loads((root / 'resource_usage.json').read_text())
    remaining = campaign_remaining_hours(spec, entries)
    runs, models = planned_runs(spec, root)
    counts = (len(runs), sum(r['kind'] == 'train' for r in runs), sum(r['kind'] == 'eval' for r in runs))
    if counts != (spec['planned_new_runs'], spec['planned_new_training_runs'], spec['planned_evaluation_runs']):
        raise ValueError('Frozen run matrix changed')
    validate_inputs(spec, models)
    if args.dry_run:
        print(json.dumps({'campaign': spec['campaign'], 'planned_runs': counts[0], 'new_training_runs': counts[1],
                          'evaluation_runs': counts[2], 'adapters': len(models),
                          'remaining_campaign_gpu_hours': remaining, 'run_order': [r['run_id'] for r in runs]}, indent=2))
        return
    for run in runs:
        directory = root / 'runs' / run['run_id']
        if directory.exists():
            verify_completed(directory, run, spec)
            print('reuse', run['run_id'], flush=True)
            continue
        command = [sys.executable, '-m', 'tool_calling_lab.cli', 'run', '--config', spec['model_config'],
                   '--campaign', str(SPEC_PATH), '--hours', str(spec['max_hours_per_run'])]
        for key in ('run_id', 'kind', 'protocol', 'split', 'selection_seed', 'seed', 'strategy', 'manifest'):
            command += ['--' + key.replace('_', '-'), str(run[key])]
        if run['adapter']:
            command += ['--adapter', run['adapter']]
        subprocess.run(command, check=True)
    from tool_calling_lab.reporting import collect
    collect(root)


if __name__ == '__main__':
    main()
