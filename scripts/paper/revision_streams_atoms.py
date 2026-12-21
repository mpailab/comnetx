#!/usr/bin/env python3
"""Compare residual atom policies while conditioning on the same observed hierarchy.

The control uses only the finest row to construct the first pass. Each control
partition is discarded immediately. The three-level replay drives the next step.
No timing measurements are taken for comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from revision_streams import (ENDS, FILES, ROOT, Optimizer, array_hash, digest,
                              score, sparse)
from revision_streams_verify import daily_events, edge_arrays, require


def observe(data, archived, day):
    n = archived['universe']
    ids, events, _, _ = daily_events(data, archived)
    require(len(ids) == n, 'Vertex universe mismatch')
    initial = torch.from_numpy(day['initial'].astype(np.int64))
    counts = Counter()
    for block in events[:730]:
        counts.update(block)
    previous = edge_arrays(counts, n)[0]
    normal = Optimizer(sparse(n, previous), communities=initial, subcoms_depth=3)
    rows = []
    for i, step in enumerate(archived['trajectories']['mixed']):
        recorded = step['methods']['r1']
        counts.subtract(events[i])
        counts.update(events[730+i])
        current = edge_arrays(+counts, n)[0]
        require(array_hash(current) == step['edge_sha256'], 'Snapshot mismatch')
        added = np.setdiff1d(current, previous, assume_unique=True)
        removed = np.setdiff1d(previous, current, assume_unique=True)
        delta = sparse(n, added, removed)
        before = normal.coms.clone()
        previous_fine = day[f'mixed_{i}_r1'] if i else day['initial'][0]
        require(np.array_equal(previous_fine, before[0].numpy()), 'Previous finest labels changed')
        touched = normal.update_adj(delta)
        expanded = normal.neighborhood(normal.runtime_adj(), touched, step=1)
        scope = normal._community_closure(before[0], torch.where(expanded)[0])
        residual = scope & ~expanded
        coarse_count = int(torch.unique(before[-1, residual]).numel())
        fine_count = int(torch.unique(before[0, residual]).numel())
        require(coarse_count <= fine_count, 'Residual order inconsistent with nesting')
        k = int(expanded.sum())
        require((k, int(scope.sum()), k+coarse_count) ==
                (recorded['neighborhood'], recorded['region'], recorded['quotient']),
                'Region or atom count mismatch')
        # A one-level copy of the same finest row uses it as its coarsest row.
        # Its graph, neighborhood, closure and detector settings are the same.
        control = Optimizer(normal.runtime_adj(), communities=before[:1].clone(), subcoms_depth=1)
        require(torch.equal(control.coms[0], before[0]), 'Changed control input')
        require(torch.equal(control.adj.indices(), normal.adj.indices()) and
                torch.equal(control.adj.values(), normal.adj.values()), 'Different graph')
        require(torch.equal(control._community_closure(control.coms[0], torch.where(expanded)[0]),
                            scope), 'Different region')
        normal.run(expanded, collect_profile=True)
        control.run(expanded, collect_profile=True)
        require(Optimizer.hierarchy_is_nested(normal.coms), 'Replay lost nesting')
        for opt, expected in ((normal, k+coarse_count), (control, k+fine_count)):
            level = opt.last_run_profile['levels'][0]
            require(level['contracted_nodes'] == expected, 'Unexpected quotient size')
            require(level['closure_vertices'] == int(scope.sum()), 'Unexpected region size')
        y1 = control.coms[0].numpy()
        y3 = normal.coms[0].numpy()
        require(np.array_equal(day[f'mixed_{i+1}_r1'], y3), 'Three-level replay mismatch')
        coarse_q, fine_q = score(current, y3), score(current, y1)
        require(abs(coarse_q-recorded['q']) < 1e-12, 'Replay modularity mismatch')
        if coarse_count == fine_count:
            require(np.array_equal(y1, y3), 'Equal atom partitions returned different labels')
        rows.append(dict(day_utc=step['day_utc'], hierarchy_before_sha256=array_hash(before.numpy()),
                         neighborhood=k, region=int(scope.sum()), k0_coarse=k+coarse_count,
                         k0_fine=k+fine_count, q_coarse=coarse_q, q_fine=fine_q,
                         q_coarse_minus_fine=coarse_q-fine_q,
                         y_coarse_sha256=array_hash(y3), y_fine_sha256=array_hash(y1)))
        previous = current
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True, help='Completed stream campaign')
    p.add_argument('--output', type=Path, required=True, help='New JSON file of paired first passes')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new atom-control output file.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = args.results/'manifest.json'
    metadata = json.loads(manifest.read_text())
    for path, checksum in metadata['source_sha256'].items():
        require(digest(ROOT/path) == checksum, 'The measured source differs')
    result = dict(script_sha256=digest(Path(__file__)), streams_manifest_sha256=digest(manifest),
                  mode='mixed', radius=1, replay_depth=3, control_depth=1, periods=[])
    all_rows = []
    for name, checksum in FILES.items():
        f = args.data / (name+'.txt.gz')
        require(digest(f) == checksum, 'Unexpected SNAP data')
        raw = np.loadtxt(f, dtype=np.int64)
        for end in ENDS:
            prefix = args.results/f'{name}-{end.isoformat()}'
            for suffix in ('.json', '.npz'):
                path = prefix.with_suffix(suffix)
                require(digest(path) == metadata['output_sha256'][path.name], 'Changed archive')
            archived = json.loads(prefix.with_suffix('.json').read_text())
            with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as labels:
                updates = observe(raw, archived, labels)
            result['periods'].append(dict(dataset=name, end_exclusive_utc=end.isoformat(), rows=updates))
            all_rows.extend(updates)
            print(name, end, 'changes', [(r['day_utc'], r['k0_coarse'], r['k0_fine'],
                  r['q_coarse_minus_fine']) for r in updates if r['k0_coarse'] < r['k0_fine']], flush=True)
    saved = [r['k0_fine']-r['k0_coarse'] for r in all_rows]
    gaps = [r['q_coarse_minus_fine'] for r in all_rows]
    result['summary'] = dict(steps=len(saved), strictly_smaller=sum(x>0 for x in saved),
                             equal_size=sum(x==0 for x in saved), max_vertices_saved=max(saved),
                             identical_labels=sum(r['y_fine_sha256'] == r['y_coarse_sha256']
                                                  for r in all_rows),
                             higher_q=sum(x>0 for x in gaps), lower_q=sum(x<0 for x in gaps),
                             max_abs_q_gap=max(map(abs,gaps)))
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(result['summary'])


if __name__ == '__main__':
    main()
