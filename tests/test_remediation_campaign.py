import importlib.util
import json
from pathlib import Path


def test_campaign_is_complete_and_has_no_duplicate_runs():
    loader = importlib.util.spec_from_file_location('r3_campaign', Path('scripts/run_remediation.py'))
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    spec = json.loads(Path('configs/remediation_campaign.json').read_text())
    runs, models = module.planned_runs(spec, Path('/artifacts'))
    assert len(runs) == len({r['run_id'] for r in runs}) == 50
    assert len(models) == 9
    train = [r for r in runs if r['kind'] == 'train']
    assert {(r['strategy'], r['seed']) for r in train} == {
        (method, seed) for method in ('random_added', 'targeted_added') for seed in (42, 43, 44)}
    assert all(r['selection_seed'] == 42 and r['adapter'] is None for r in train)
    for model in models:
        evaluated = [r for r in runs if r['kind'] == 'eval' and r['adapter'] == model['adapter']]
        assert {r['split'] for r in evaluated} == {'dev', 'test', 'unseen_test', 'recovery_test'}
        assert len(evaluated) == 4
        assert all(r['protocol'] == 'legacy' for r in evaluated)
    first_test = next(i for i, r in enumerate(runs) if r['split'] != 'dev')
    assert all(r['split'] != 'dev' for r in runs[first_test:])
    assert sum(r['kind'] == 'train' for r in runs[:first_test]) == 6
