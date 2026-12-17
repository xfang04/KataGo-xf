"""KataGo Selfplay counters. No engine invocation, only read completed logs."""
import argparse
import csv
import math
from pathlib import Path
import re
import sys
import tempfile


LABELS = {
    'games': 'Final games finished', 'moves': 'Final moves played',
    'new_rows': 'Final data rows', 'nn_rows': 'Final NN rows',
    'nn_batches': 'Final NN batches', 'nn_avg_batch': 'Final NN avg batch size',
    'nn_cache_hits': 'Final NN cache hits', 'selfplay_runtime_s': 'Total selfplay runtime (seconds)',
}


def rates(t):
    sec, nn, hits = t['selfplay_runtime_s'], t['nn_rows'], t['nn_cache_hits']
    return dict(nn_eval_s=round(nn/sec, 3), nn_batches_s=round(t['nn_batches']/sec, 4),
                nn_cache_pct=round(100*hits/(nn+hits), 4) if nn else '',
                nn_per_move=round(nn/t['moves'], 4) if t['moves'] else '',
                moves_s=round(t['moves']/sec, 4), data_rows_h=round(3600*t['new_rows']/sec, 2),
                data_per_1k_nn=round(1000*t['new_rows']/nn, 5) if nn else '')


def parse(text):
    # A cycle log can contain both a gatekeeper and a selfplay summary.
    if 'Total selfplay runtime (seconds):' not in text:
        raise ValueError('no final selfplay timer')
    data = {}
    for key, label in LABELS.items():
        values = re.findall(re.escape(label)+r': ([0-9.eE+-]+)\s*$', text, re.M)
        if len(values) != 1:
            raise ValueError(f'{label}: expected one value, got {len(values)}')
        data[key] = float(values[0]) if key in ('nn_avg_batch','selfplay_runtime_s') else int(values[0])
    if data['selfplay_runtime_s'] <= 0 or not data['games']:
        raise ValueError('invalid game count or runtime')
    if not math.isclose(data['nn_avg_batch'], data['nn_rows']/max(1,data['nn_batches']), rel_tol=1e-5):
        raise ValueError('batch size inconsistent with row count')
    return data


def enrich(row, text):
    sp = text.rsplit(' Selfplay\n', 1)[-1].split(' Shuffle\n', 1)[0]
    data = parse(sp)
    for key in ('games','moves','new_rows'):
        if data.pop(key) != int(row[key]):
            raise ValueError(f'{key} differs from cycle record')
    row.update(data, **rates(dict(data, moves=int(row['moves']), new_rows=int(row['new_rows']))))


def save_cycles(path, rows):
    # Backfill the old schema on the first update. Preserve the wall-clock fields.
    for row in rows:
        if row.get('selfplay_runtime_s'):
            continue
        try:
            enrich(row, (path.parent/'logs'/row['cycle']/'cycle.log').read_text())
        except (OSError, ValueError) as exc:
            print(f"Selfplay stats missing for {row['cycle']}: {exc}", file=sys.stderr)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, newline='', delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def scan(root, run):
    for idx, file in enumerate(sorted((root/'selfplay').glob('log*.log')), 1):
        text = file.read_text()
        names = re.findall(r'Loaded latest neural net (\S+) from:', text)
        if names == ['random']:
            continue
        if len(names) != 1 or 'Total selfplay runtime (seconds):' not in text:
            print('Skipped', file.name, file=sys.stderr)
            continue
        cfg = dict(re.findall(r'^(\w+) = (\S+)', text, re.M))
        data = parse(text)
        backend = re.search(r'(TensorRT|Cuda) backend thread 0: Found GPU', text)
        threads = '/'.join(cfg[k] for k in ('numGameThreads','nnMaxBatchSize','numNNServerThreadsPerModel'))
        name = names[0]
        arch, model = name.split('_run-')
        yield dict(run=run, index=idx, log=file.name, architecture=arch, model=model,
                   backend=backend[1] if backend else 'unknown',
                   visits=cfg['maxVisits']+'/'+cfg['cheapSearchVisits'],
                   cheap_prob=cfg['cheapSearchProb'], concurrency=threads,
                   **data, **rates(data))


def aggregate(rows):
    totals = {k:sum(r[k] for r in rows) for k in LABELS if k != 'nn_avg_batch'}
    return dict(count=len(rows), **totals, nn_avg_batch=round(totals['nn_rows']/totals['nn_batches'], 3),
                **rates(totals))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    rows = [row for root in args.runs for row in scan(root, root.name)]
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
