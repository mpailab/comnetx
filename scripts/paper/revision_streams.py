#!/usr/bin/env python3
"""Paired CPU tests of full and local Leiden on chronological sliding windows.

Supply the original SNAP archives in --data. Use --resume to reuse complete
periods from an interrupted run with the same sources, inputs and environment.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ['COMNETX_PUBLIC_LEIDEN_ONLY'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
from launcher import compute_initial_partition
from optimizer import Optimizer
from baselines.dgc import AlgorithmOptions

FILES = {
    'sx-mathoverflow': 'cdc635fda76dab06ab02ca242563fa333bb83d096571342ef0326d85ff0c04da',
    'sx-askubuntu': '54af4be03bf77030e8894e445679c4e20614f0b82d68fc8cb49431f70e07a0f6',
}
ENDS = (date(2014, 2, 21), date(2016, 3, 6))
WINDOW = 730
STEPS = 14
DEPTH = 3
DAY = 86400
MODES = {'mixed': (None, 0, 1, 2), 'expiration': (None, 1)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def array_hash(a):
    return sha256(np.asarray(a, dtype='<i8').tobytes()).hexdigest()


def stamp(utc_date):
    return (utc_date - date(1970, 1, 1)).days * DAY


def sparse(n, plus, minus=()):
    keys = np.concatenate((plus, np.asarray(minus, dtype=np.int64)))
    uv = np.stack((keys // n, keys % n))
    indices = torch.from_numpy(np.hstack((uv, uv[::-1])))
    weights = torch.ones(keys.size, dtype=torch.float32)
    weights[len(plus):] = -1
    return torch.sparse_coo_tensor(indices, weights.repeat(2), (n, n)).coalesce()


def score(edges, labels):
    # One undirected unit edge per sorted pair. Accumulate degrees by block.
    n = len(labels)
    a = labels[edges // n]
    b = labels[edges % n]
    volumes = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    return np.count_nonzero(a == b) / len(a) - float(np.sum((volumes / (2 * len(a))) ** 2))


def update(model, batch, radius, current, before):
    # End-to-end from a prepared tensor of signed changes through committed labels.
    started = time.perf_counter_ns()
    touched = model.update_adj(batch, return_mask=radius is not None)
    if radius is None:
        assignment = model.local_algorithm(model.runtime_adj(), model.runtime_features(),
                                           labels=model.coms[0])
        model.set_communities(assignment.unsqueeze(0))
    else:
        expanded = model.neighborhood(model.runtime_adj(), touched, step=radius)
        model.run(expanded)
    elapsed = time.perf_counter_ns() - started

    n = model.nodes_num
    # All checks, label copying, diagnostics and scoring are outside the timer.
    assert model.hierarchy_is_nested(model.coms)
    rows, cols = model.adj.indices().numpy()
    assert np.all(model.adj.values().numpy() == 1)
    assert np.array_equal(rows[rows < cols] * n + cols[rows < cols], current)
    assert np.array_equal(np.sort(cols[rows > cols] * n + rows[rows > cols]), current)
    assert len(rows) == 2 * len(current)
    labels = model.coms[0].numpy().copy()
    q = score(current, labels)
    assert abs(q - model.modularity()) < 1e-5
    stats = dict(elapsed_ns=elapsed, q=q, label_sha256=array_hash(labels),
                 groups=len(np.unique(labels)))
    if radius is not None:
        scoped = model._community_closure(before[0], torch.where(expanded)[0])
        untouched = ~scoped
        assert torch.equal(before[0, untouched], model.coms[0, untouched])
        b = int(expanded.sum())
        k = b + int(torch.unique(before[-1, scoped & ~expanded]).numel())
        stats.update(endpoints=int(touched.sum()), neighborhood=b,
                     region=int(scoped.sum()), quotient=k)
        if radius == 1:
            stats.update(hierarchy_before_sha256=array_hash(before.numpy()),
                         fine_quotient=b + int(torch.unique(before[0, scoped & ~expanded]).numel()))
    return stats, labels


def trial(dataset, raw, end, out):
    start = end - timedelta(days=WINDOW + STEPS)
    split = end - timedelta(days=STEPS)
    # All records with equal timestamps stay together. Row order within a day is immaterial.
    stop, first = stamp(end), stamp(split)
    valid = raw[raw[:, 0] != raw[:, 1]]
    prior = np.unique(valid[valid[:, 2] < first, :2])
    prior_any = np.unique(raw[raw[:, 2] < first, :2])
    records = valid[(valid[:, 2] >= stamp(start)) & (valid[:, 2] < stop)]
    ids, inv = np.unique(records[:, :2], return_inverse=True)
    n = len(ids)
    uv = np.sort(inv.reshape((-1, 2)), axis=1)
    keys = uv[:, 0] * n + uv[:, 1]
    ts = records[:, 2]
    initial = np.unique(keys[ts < first])
    start_adj = sparse(n, initial)
    seed, _ = compute_initial_partition(start_adj, dataset, 0, subcoms_depth=DEPTH)
    assert Optimizer.hierarchy_is_nested(seed)
    active = np.unique(uv[ts < first])
    unseen = np.setdiff1d(np.arange(n), active)
    for level in seed:
        assert np.all(np.bincount(level.numpy(), minlength=n)[unseen] == 1)
    trials = dict(dataset=dataset, start_utc=start.isoformat(), first_update_day_utc=split.isoformat(),
                  end_exclusive_utc=end.isoformat(), universe=n, nonself_records=len(ts),
                  initial_edges=len(initial), initial_active=len(active),
                  initial_q=score(initial, seed[0].numpy()), id_order_sha256=array_hash(ids),
                  initial_label_sha256=array_hash(seed.numpy()), trajectories={})
    arrays = {'initial': seed.numpy().astype(np.int32)}
    for mode, radii in MODES.items():
        variants = [('full' if r is None else f'r{r}', r) for r in radii]
        models = {name: Optimizer(start_adj, communities=seed[:1 if r is None else DEPTH].clone(),
                                  subcoms_depth=1 if r is None else DEPTH)
                  for name, r in variants}
        steps = []
        current = initial
        seen = set(active.tolist())
        for i in range(1, STEPS+1):
            day_end = first + i * DAY
            upper = day_end if mode == 'mixed' else first
            nxt = np.unique(keys[(ts >= day_end-WINDOW*DAY) & (ts < upper)])
            add = np.setdiff1d(nxt, current, assume_unique=True)
            delete = np.setdiff1d(current, nxt, assume_unique=True)
            assert len(delete) and (len(add) > 0) == (mode == 'mixed')
            delta = sparse(n, add, delete)
            arrived = np.array(sorted(set(np.r_[add // n, add % n].tolist()) - seen),
                               dtype=np.int64)
            seen.update(arrived.tolist())
            row = dict(day_utc=(split+timedelta(days=i-1)).isoformat(),
                       inserted=len(add), deleted=len(delete), edges=len(nxt),
                       activated=len(arrived), first_nonself=len(np.setdiff1d(ids[arrived], prior)),
                       first_ever=len(np.setdiff1d(ids[arrived], prior_any)),
                       edge_sha256=array_hash(nxt), frozen_q=score(nxt, seed[0].numpy()),
                       methods={})
            # Rotate who runs first. Each trajectory preserves its own state.
            offset = (i-1) % len(variants)
            for name, radius in variants[offset:]+variants[:offset]:
                opt = models[name]
                before = opt.coms.clone()
                for level in before:
                    assert np.all(np.bincount(level.numpy(), minlength=n)[arrived] == 1)
                stats, y = update(opt, delta, radius, nxt, before)
                row['methods'][name] = stats
                arrays[f'{mode}_{i}_{name}'] = y.astype(np.int32)
            steps.append(row)
            current = nxt
            print(dataset, end, mode, i, ' '.join(f'{s["q"]:.5f}' for s in row['methods'].values()),
                  flush=True)
        assert len(seen) == (n if mode == 'mixed' else len(active))
        trials['trajectories'][mode] = steps
    base = out / f'{dataset}-{end.isoformat()}'
    np.savez_compressed(base.with_suffix('.npz'), **arrays)
    trials['labels_npz_sha256'] = digest(base.with_suffix('.npz'))
    base.with_suffix('.json').write_text(json.dumps(trials, indent=2)+'\n')


def save_manifest(path, manifest):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2)+'\n')
    temp.replace(path)


def checkpoint(out, settings, resume):
    """Only reuse pairs of files committed together after a complete period."""
    final = out / 'manifest.json'
    partial = out / 'partial.json'
    if not any(out.iterdir()):
        manifest = dict(settings, started_utc=datetime.now(timezone.utc).isoformat(), output_sha256={})
        save_manifest(partial, manifest)
        return manifest
    if not resume or not (final.exists() or partial.exists()):
        raise FileExistsError('Supply an empty output directory or resume a previous stream run.')
    prior = json.loads((final if final.exists() else partial).read_text())
    if any(prior.get(k) != value for k, value in settings.items()):
        raise ValueError('Stream settings, environment or sources changed. Start a new run.')
    periods = [{f'{dataset}-{end}.{ext}' for ext in ('npz', 'json')}
               for dataset in FILES for end in ENDS]
    files = set(prior['output_sha256'])
    if not any(files == set().union(*periods[:i]) for i in range(len(periods)+1)):
        raise ValueError('Unexpected stream checkpoint contents')
    if final.exists() and files != set().union(*periods):
        raise ValueError('Incomplete final stream manifest')
    for name, sha in prior['output_sha256'].items():
        if digest(out / name) != sha:
            raise ValueError(f'Changed stream output: {name}')
    return prior


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cpu', default=platform.processor(), help='CPU model string for manifest')
    p.add_argument('--resume', action='store_true', help='Reuse completed and verified periods')
    args = p.parse_args()
    if AlgorithmOptions is not None:
        raise RuntimeError('Use the public Leiden-only environment without the optional binding.')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    files = [Path(__file__).relative_to(ROOT), *[Path('src') / name for name in
             ('launcher.py', 'optimizer.py', 'sparse.py', 'metrics.py', 'baselines/leiden.py',
              'baselines/dgc.py')]]
    settings = dict(python=platform.python_version(),
                    platform=platform.platform(), cpu=args.cpu, torch_threads=torch.get_num_threads(),
                    torch_interop=torch.get_num_interop_threads(),
                    packages={s: version(s) for s in ('numpy', 'scipy', 'torch', 'scikit-learn',
                                                      'igraph', 'leidenalg')},
                    input_sha256=FILES, source_sha256={str(f): digest(ROOT / f) for f in files},
                    days=WINDOW, shifts=STEPS, depth=DEPTH, radius={k:list(v) for k,v in MODES.items()},
                    thread_env={k: os.environ.get(k) for k in
                                ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
                                 'MKL_NUM_THREADS')})
    for dataset, expected in FILES.items():
        if digest(args.data / (dataset+'.txt.gz')) != expected:
            raise ValueError(f'Unexpected SNAP checksum for {dataset}')
    manifest = checkpoint(args.out, settings, args.resume)
    if (args.out / 'manifest.json').exists():
        print('Verified completed stream campaign.')
        return
    for dataset in FILES:
        remaining = [end for end in ENDS if f'{dataset}-{end}.json' not in manifest['output_sha256']]
        if not remaining:
            continue
        raw = np.loadtxt(args.data / (dataset+'.txt.gz'), dtype=np.int64)
        assert ENDS[0]+timedelta(days=WINDOW+STEPS) == ENDS[1]
        assert raw[:,2].max()//DAY*DAY == stamp(ENDS[1])
        for end in remaining:
            trial(dataset, raw, end, args.out)
            for ext in ('npz', 'json'):
                name = f'{dataset}-{end}.{ext}'
                manifest['output_sha256'][name] = digest(args.out / name)
            save_manifest(args.out / 'partial.json', manifest)
    manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
    save_manifest(args.out / 'partial.json', manifest)
    (args.out / 'partial.json').replace(args.out / 'manifest.json')


if __name__ == '__main__':
    main()
