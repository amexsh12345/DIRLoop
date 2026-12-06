"""Reserve a class-stratified 10% of original train; leave original test intact."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from datasets.protocol import read_records


def make_splits(train, test, dataset, output, seed=2027):
    train_rows, test_rows = read_records(train, dataset), read_records(test, dataset)
    if {r[0] for r in train_rows} & {r[0] for r in test_rows}:
        raise ValueError('Original train/test overlap; repair source lists first.')
    groups = defaultdict(list)
    for row in train_rows:
        groups[row[1]].append(row)
    rng = random.Random(seed)
    training, validation = [], []
    for label in sorted(groups):
        rows = sorted(groups[label])
        if len(rows) < 2:
            raise ValueError(f'Class {label} needs at least two original training samples.')
        rng.shuffle(rows)
        n = min(len(rows)-1, max(1, round(len(rows)*0.1)))
        validation.extend(rows[:n])
        training.extend(rows[n:])
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    names = {s: out/(f'{s}.csv' if dataset == 'CREMAD' else f'ks_{s}_overlap.txt') for s in ('train', 'valid', 'test')}
    if any(p.exists() for p in names.values()):
        raise FileExistsError('Split output already exists; use a new directory to avoid changing a frozen protocol.')
    for split, rows in (('train', training), ('valid', validation), ('test', test_rows)):
        with names[split].open('w', encoding='utf-8', newline='') as f:
            if dataset == 'CREMAD':
                csv.writer(f).writerows(sorted(rows))
            else:
                f.writelines(f'{sample} {label}\n' for sample, label in sorted(rows))
    (out/'protocol.json').write_text(json.dumps({'seed': seed, 'validation_fraction': 0.1, 'original_train': str(Path(train).resolve()), 'original_test': str(Path(test).resolve()), 'counts': {'train': len(training), 'valid': len(validation), 'test': len(test_rows)}}, indent=2))
    return names


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['CREMAD', 'KineticSound'], required=True)
    p.add_argument('--train', required=True)
    p.add_argument('--test', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=2027)
    a = p.parse_args()
    print(make_splits(a.train, a.test, a.dataset, a.out, a.seed))
