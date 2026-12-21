#!/usr/bin/env python3
"""Verify the temporal trajectories and, with SNAP inputs, rebuild every graph and score.

Requires only NumPy. This verifier does not import the experiment code or run a detector.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METHODS = {'mixed': ('full', 'r0', 'r1', 'r2'), 'expiration': ('full', 'r1')}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_digest(values, expected):
    actual = sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()
    require(actual == expected, f'Array digest {actual} differs from {expected}')


def daily_events(raw, d):
    """Encode one unordered edge key per event and bucket keys by UTC day."""
    first_day = (date.fromisoformat(d['start_utc']) - date(1970, 1, 1)).days
    days = raw[:, 2] // 86400 - first_day
    earlier = days < 730
    keep = raw[:, 0] != raw[:, 1]
    prior_all = set(raw[earlier, :2].ravel())
    prior_nonself = set(raw[earlier & keep, :2].ravel())
    use = (days >= 0) & (days < 744) & keep
    a, b = raw[use, :2].T
    ids = np.union1d(a, b)
    check_digest(ids, d['id_order_sha256'])
    require(len(a) == d['nonself_records'] and len(ids) == d['universe'], 'Period size')
    x, y = np.searchsorted(ids, np.minimum(a, b)), np.searchsorted(ids, np.maximum(a, b))
    blocks = [Counter() for _ in range(744)]
    for day, key in zip(days[use], x * len(ids) + y):
        blocks[day][int(key)] += 1
    return ids, blocks, prior_all, prior_nonself


def edge_arrays(counts, n):
    keys = np.asarray(sorted(counts), dtype=np.int64)
    u, v = np.divmod(keys, n)
    degree = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    return keys, u, v, degree


def check_q(labels, graph, expected):
    _, u, v, degree = graph
    # Count within-community edges and sum degrees by block independently.
    m = len(u)
    joined = (labels[u] == labels[v]).sum()
    vol = np.bincount(labels, weights=degree)
    q = joined / m - np.sum(vol * vol) / (4 * m * m)
    require(abs(q - expected) < 1.e-12, f'Q mismatch {q}, {expected}')


def record_summary(d):
    n = d['universe']
    for mode, rows in d['trajectories'].items():
        full = [r['methods']['full'] for r in rows]
        tf = sum(r['elapsed_ns'] for r in full) / 1.e9
        for key in METHODS[mode][1:]:
            local = [r['methods'][key] for r in rows]
            tl = sum(x['elapsed_ns'] for x in local) / 1.e9
            gaps = [l['q'] - f['q'] for l, f in zip(local, full)]
            yield dict(dataset=d['dataset'], end=d['end_exclusive_utc'], mode=mode,
                       radius=int(key[-1]), n=n, initial_edges=d['initial_edges'],
                       inserted=sum(r['inserted'] for r in rows), deleted=sum(r['deleted'] for r in rows),
                       activated=sum(r['activated'] for r in rows), first_ever=sum(r['first_ever'] for r in rows),
                       full_q=full[-1]['q'], local_q=local[-1]['q'], delta_q=gaps[-1],
                       max_abs_gap=max(map(abs, gaps)), mean_abs_gap=math.fsum(map(abs, gaps))/len(rows),
                       full_s=tf, local_s=tl, ratio=tf/tl,
                       region_pct=sum(l['region'] for l in local)*100/(len(local)*n),
                       quotient_pct=sum(l['quotient'] for l in local)*100/(len(local)*n),
                       frozen_q=rows[-1]['frozen_q'])


def verify_period(file, raw=None):
    d = json.loads(file.read_text())
    archive = file.with_suffix('.npz')
    require(digest(archive) == d['labels_npz_sha256'], 'Label archive checksum')
    n = d['universe']
    start = date.fromisoformat(d['start_utc'])
    first = date.fromisoformat(d['first_update_day_utc'])
    require(first == start + timedelta(days=730), 'History')
    require(first + timedelta(days=14) == date.fromisoformat(d['end_exclusive_utc']), 'Horizon')
    with np.load(archive, allow_pickle=False) as labels:
        initial = labels['initial']
        require(initial.shape == (3, n), 'Bad hierarchy')
        check_digest(initial, d['initial_label_sha256'])
        for a, b in zip(initial[:-1], initial[1:]):
            require(np.array_equal(b[a], b), 'Initial hierarchy is not nested')
        require(len(labels.files) == 85 and set(d['trajectories']) == set(METHODS), 'Campaign incomplete')
        if raw is not None:
            ids, blocks, prior, nonself = daily_events(raw, d)
            source = Counter()
            for block in blocks[:730]:
                source.update(block)
            graph = edge_arrays(source, n)
            check_q(initial[0], graph, d['initial_q'])
            require(len(source) == d['initial_edges'], 'Initial edges')
            require(np.count_nonzero(graph[-1]) == d['initial_active'], 'Active vertices')
            for layer in initial:
                require(np.all(np.bincount(layer, minlength=n)[graph[-1] == 0] == 1),
                        'Inactive user is not an initial singleton')
        for mode, methods in METHODS.items():
            rows = d['trajectories'][mode]
            require(len(rows) == 14, 'Time steps')
            m = d['initial_edges']
            prev = {name: initial[0] for name in methods}
            if raw is not None:
                active = source.copy()
                observed = set(np.nonzero(edge_arrays(active, n)[-1])[0])
            for j, row in enumerate(rows):
                require(row['day_utc'] == (first + timedelta(days=j)).isoformat(), 'Date mismatch')
                require(set(row['methods']) == set(methods), 'Methods')
                require(row['deleted'] > 0 and ((row['inserted'] > 0) == (mode == 'mixed')), 'Change types')
                m += row['inserted'] - row['deleted']
                require(row['edges'] == m, 'Edge count')
                if raw is not None:
                    old = set(active)
                    active.subtract(blocks[j])
                    if mode == 'mixed':
                        active.update(blocks[j+730])
                    require(min(active.values()) >= 0, 'Negative multiplicity')
                    active = +active
                    add = set(active)-old
                    delete = old-set(active)
                    require((len(add), len(delete)) == (row['inserted'], row['deleted']), 'Signed changes')
                    graph = edge_arrays(active, n)
                    keys, u, v, degree = graph
                    check_digest(keys, row['edge_sha256'])
                    check_q(initial[0], graph, row['frozen_q'])
                    changed = np.asarray(sorted(add | delete))
                    affected = np.union1d(changed // n, changed % n)
                    new = set(np.nonzero(degree)[0]) - observed
                    observed.update(new)
                    names = set(ids[list(new)])
                    require((len(names), len(names-prior), len(names-nonself)) ==
                            (row['activated'], row['first_ever'], row['first_nonself']), 'Activation')
                for method in methods:
                    y = labels[f'{mode}_{j+1}_{method}']
                    stats = row['methods'][method]
                    require(y.shape == (n,) and 0 <= y.min() and y.max() < n, 'Partition IDs')
                    require(stats['elapsed_ns'] > 0, 'Invalid time')
                    check_digest(y, stats['label_sha256'])
                    require(len(np.unique(y)) == stats['groups'], 'Group count')
                    if raw is not None:
                        check_q(y, graph, stats['q'])
                        before = prev[method]
                        require(np.all(np.bincount(before, minlength=n)[list(new)] == 1),
                                'First activation not from singleton')
                        if method != 'full':
                            ball = np.zeros(n, dtype=bool)
                            ball[affected] = True
                            for _ in range(int(method[-1])):
                                extra_u, extra_v = u[ball[v]], v[ball[u]]
                                ball[extra_u] = ball[extra_v] = True
                            scope = np.isin(before, before[ball])
                            require((len(affected), int(ball.sum()), int(scope.sum())) ==
                                    (stats['endpoints'], stats['neighborhood'], stats['region']),
                                    'Region construction')
                            require(np.array_equal(before[~scope], y[~scope]), 'Outside labels changed')
                            residual = scope & ~ball
                            # The archive stores the finest row after each update. Only the
                            # first pass of day one has the entire pre-update hierarchy.
                            k = stats['quotient']
                            limit = int(ball.sum()) + len(np.unique(before[residual]))
                            require(ball.sum() + int(residual.any()) <= k <= limit, 'Quotient bound')
                            if method == 'r1':
                                require(stats['fine_quotient'] == limit, 'Fine quotient size')
                            if j == 0:
                                require(k == ball.sum()+len(np.unique(initial[-1, residual])),
                                        'First quotient size')
                    prev[method] = y
            require(sum(r['activated'] for r in rows) ==
                    (n - d['initial_active'] if mode == 'mixed' else 0), 'Activation count')
    return list(record_summary(d))


def check_atom_replay(d, path):
    """Verify the same-state residual-policy control without calling a solver."""
    a = json.loads(path.read_text())
    require(digest(ROOT/'scripts/paper/revision_streams_atoms.py') == a['script_sha256'],
            'Atom-control source checksum')
    require(digest(d/'manifest.json') == a['streams_manifest_sha256'], 'Different stream campaign')
    require((a['mode'], a['radius'], a['replay_depth'], a['control_depth']) == ('mixed', 1, 3, 1),
            'Unexpected control definition')
    saved, gaps, identical = [], [], 0
    expected = {(name, end) for name in ('sx-askubuntu', 'sx-mathoverflow')
                for end in ('2014-02-21', '2016-03-06')}
    for period in a['periods']:
        site, end = period['dataset'], period['end_exclusive_utc']
        expected.remove((site, end))
        prefix = d / f'{site}-{end}'
        traces = json.loads(prefix.with_suffix('.json').read_text())['trajectories']['mixed']
        require(len(traces) == len(period['rows']) == 14, 'Incomplete replay')
        with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as labels:
            for i, (step, control) in enumerate(zip(traces, period['rows'])):
                observed = step['methods']['r1']
                if i == 0:
                    check_digest(labels['initial'], control['hierarchy_before_sha256'])
                require(observed['hierarchy_before_sha256'] == control['hierarchy_before_sha256'],
                        'Changed pre-update hierarchy')
                require(step['day_utc'] == control['day_utc'], 'Wrong replay day')
                require(control['region'] == observed['region'] and
                        control['neighborhood'] == observed['neighborhood'], 'Changed input region')
                require(control['k0_coarse'] == observed['quotient'] and
                        control['k0_fine'] == observed['fine_quotient'] >= observed['quotient'],
                        'Unexpected atom counts')
                require(control['y_coarse_sha256'] == observed['label_sha256'] and
                        control['q_coarse'] == observed['q'], 'Different three-level replay')
                gap = control['q_coarse'] - control['q_fine']
                require(math.isfinite(gap) and gap == control['q_coarse_minus_fine'], 'Wrong Q gap')
                equal = control['y_coarse_sha256'] == control['y_fine_sha256']
                difference = control['k0_fine'] - control['k0_coarse']
                require(difference > 0 or equal, 'Equal atom partitions gave different labels')
                require(not equal or gap == 0, 'Equal labels gave different modularity')
                identical += int(equal)
                saved.append(difference)
                gaps.append(gap)
    require(not expected and len(saved) == 56, 'Missing atom-control period')
    require(a['summary'] == dict(steps=len(saved), strictly_smaller=sum(x > 0 for x in saved),
                                 equal_size=saved.count(0), max_vertices_saved=max(saved),
                                 identical_labels=identical, higher_q=sum(x > 0 for x in gaps),
                                 lower_q=sum(x < 0 for x in gaps), max_abs_q_gap=max(map(abs, gaps))),
            'Replay summary')
    print('Verified 56 paired first-pass comparisons against the mixed radius-one trajectories.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True, help='Completed stream campaign')
    p.add_argument('--data', type=Path, help='Optional folder of original SNAP .txt.gz files')
    p.add_argument('--write-csv', action='store_true', help='Generate summary in a fresh run folder')
    p.add_argument('--atoms', type=Path, help='Check the archived same-state atom comparison')
    args = p.parse_args()
    d = args.results
    manifest = json.loads((d / 'manifest.json').read_text())
    for name, expected in manifest['source_sha256'].items():
        require(digest(ROOT/name) == expected, 'Source hash mismatch: '+name)
    for name, expected in manifest['output_sha256'].items():
        require(digest(d/name) == expected, 'Output hash mismatch: '+name)
    stream = StringIO()
    writer = None
    for dataset in ('sx-mathoverflow', 'sx-askubuntu'):
        raw = None
        if args.data:
            path = args.data / (dataset+'.txt.gz')
            require(digest(path) == manifest['input_sha256'][dataset], 'Bad SNAP checksum')
            raw = np.loadtxt(path, dtype=np.int64)
        for end in ('2014-02-21', '2016-03-06'):
            period = verify_period(d / f'{dataset}-{end}.json', raw)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(period[0]), lineterminator='\n')
                writer.writeheader()
            writer.writerows(period)
    target = d / 'summary.csv'
    if args.write_csv and not target.exists():
        with target.open('x') as out:
            out.write(stream.getvalue())
    else:
        require(target.read_text() == stream.getvalue(), 'Summary differs from trajectories')
    if args.atoms:
        check_atom_replay(d, args.atoms)
    print('Checked 336 runtime and partition records, 16 full/local comparisons and summary.csv.')
    if args.data:
        print('Rebuilt 112 updates from daily event counts, verified all full, local and frozen scores.')


if __name__ == '__main__':
    main()
