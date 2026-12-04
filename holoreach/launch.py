"""Launch the published HoloReach 10,000-update CUDA recipe from scratch."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

from .config import MODEL_SHA, _model_template, output_path
from .convergence import read_large_step_recipe, run_large_step
from .data import ReferenceBank
from .pose_archive import sha256

RECIPE = Path(__file__).with_name('holoreach-recipe.json')


def resolve(train, dev):
    recipe, source, cfg = read_large_step_recipe(RECIPE, None, None)
    banks = {}
    for split, path, expected in (('train', train, 10324), ('dev', dev, 1240)):
        path = path.resolve(strict=True)
        document = json.loads(path.read_text())
        if document.get('fk_aligned_v2', {}).get('model_sha') != MODEL_SHA:
            raise ValueError(f'{split} must be an FK-aligned v2 manifest for this model')
        bank = ReferenceBank(path, split=split)
        if len(bank.rows) != expected:
            raise ValueError(f'Expected {expected} real {split.upper()} episodes, found {len(bank.rows)}')
        if split == 'train' and len(bank.rows) != len(document['episodes']):
            raise ValueError('TRAIN may contain only real TRAIN episodes')
        if any(not Path(row['object_path']).is_file() for row in bank.rows):
            raise ValueError(f'{split} manifest has missing pose archives: {path}')
        bank.sample()  # Read one actual 50 Hz window before admitting the recipe.
        identities = {row.get('component_id') for row in bank.rows}
        content = {row.get('content_id') for row in bank.rows}
        if None in identities or None in content or len(content) != len(bank.rows):
            raise ValueError(f'Missing component/content identities or duplicate {split} rows')
        banks[split] = dict(path=str(path), sha256=sha256(path), episodes=len(bank.rows), components=identities, content=content)
    if any(banks['train'][key] & banks['dev'][key] for key in ('components', 'content')):
        raise ValueError('TRAIN/DEV overlap')
    _model_template()
    receipt = dict(recipe, config=asdict(cfg), train_manifest=banks['train']['path'], eval_manifest=banks['dev']['path'],
                   banks={s: {k: v for k, v in b.items() if k not in ('components', 'content')} for s, b in banks.items()})
    return receipt, source, cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-manifest', required=True, type=Path)
    parser.add_argument('--eval-manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check', action='store_true', help='Resolve and validate inputs on CPU without creating output')
    args = parser.parse_args(argv)
    try:
        resolved = resolve(args.train_manifest, args.eval_manifest)
        out = output_path(args.output, create=False)
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError('Choose a new or empty output directory')
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.check:
        print(json.dumps(dict(resolved[0], output=str(out)), indent=2, allow_nan=False))
        return 0
    import torch
    if not torch.cuda.is_available():
        parser.error('Training requires CUDA and requirements-gpu.txt; use --check for CPU validation')
    cli = SimpleNamespace(output=out, resume=None, recipe=RECIPE, updates=resolved[0]['total_updates'],
                          recipe_eval_cadence=True)
    return run_large_step(cli, None, resolved=resolved)


if __name__ == '__main__':
    raise SystemExit(main())
