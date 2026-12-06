"""Split identity checks, independent of ML libraries."""
import csv
import hashlib
import json
from pathlib import Path


def read_records(path, dataset):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig') as f:
        rows = list(csv.reader(f)) if dataset == 'CREMAD' else [line.split() for line in f if line.strip() and not line.lstrip().startswith('#')]
    records = []
    for row in rows:
        if len(row) < 2:
            raise ValueError(f'Malformed split row in {path}: {row}')
        sample = row[0].strip().replace('\\', '/')
        if sample.lower().endswith(('.wav', '.npy')):
            sample = sample[:-4]
        records.append((sample, row[-1].strip()))
    ids = [r[0] for r in records]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'Empty split or duplicate sample IDs: {path}')
    return records


def split_paths(args):
    root = Path(args.data_path or ('/data/Lab105/Datasets/CREMA-D' if args.dataset == 'CREMAD' else '/data/Lab105/Datasets/ks_new'))
    if args.dataset == 'CREMAD':
        return {s: Path(getattr(args, f'cremad_{s}_csv', '') or root/'CREMAD'/f'{s}.csv') for s in ('train', 'valid', 'test')}
    return {s: Path(getattr(args, f'ks_{s}_list', '') or root/f'ks_{s}_overlap.txt') for s in ('train', 'valid', 'test')}


def audit_splits(args):
    paths = split_paths(args)
    records = {}
    for split, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing independent {split} split: {path}. Use prepare_splits.py; test is never a validation fallback.')
        records[split] = read_records(path, args.dataset)
    for left, right in (('train', 'valid'), ('train', 'test'), ('valid', 'test')):
        common = {x[0] for x in records[left]} & {x[0] for x in records[right]}
        if common:
            raise ValueError(f'{left}/{right} sample overlap ({len(common)}): {sorted(common)[:5]}')
    return {s: {'path': str(paths[s].resolve()), 'sha256': hashlib.sha256(paths[s].read_bytes()).hexdigest(), 'samples': len(records[s])} for s in paths}


def write_audit(args, audit):
    Path(args.exp_root, 'split_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
