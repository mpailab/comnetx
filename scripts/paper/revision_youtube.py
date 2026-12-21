"""Independent one-batch edge deletion tests on SNAP's full YouTube network.

Run from the project root with input .gz and a new output directory. No
experiment directory is overwritten. No dataset is redistributed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import os
import sys
import importlib.metadata as md

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ['COMNETX_PUBLIC_LEIDEN_ONLY'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
from optimizer import Optimizer
from metrics import Metrics
from launcher import compute_initial_partition
from baselines.dgc import AlgorithmOptions
from baselines.leiden import leidenalg_partition

SOURCE = 'https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz'
SHA = 'dff1b97ba7d2fa9c59884b67dcd2275e717ff9501f86ed82ce6582ed4971f3e0'


def digest(x):
    return hashlib.sha256(x).hexdigest()


def adj(edges, n, weight):
    rows = np.r_[edges[:, 0], edges[:, 1]]
    cols = np.r_[edges[:, 1], edges[:, 0]]
    return torch.sparse_coo_tensor(torch.from_numpy(np.stack([rows, cols])),
                                   torch.full((len(rows),), float(weight)), (n, n)).coalesce()


def score(a, y):
    i, j = a.indices().numpy()
    v = y.numpy()
    w = a.values().numpy()
    assert w.min() == w.max() == 1
    strengths = np.bincount(v[i])
    internal = int((v[i] == v[j]).sum())
    ss = int(strengths @ strengths)
    q = internal / len(i) - ss / len(i)**2
    assert abs(q - Metrics.modularity(a, y)) < 1e-6
    return dict(q=q, within=internal, squared_strength=ss, groups=int(y.unique().numel()),
                labels_sha256=digest(v.tobytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if AlgorithmOptions is not None:
        raise RuntimeError('Use the public Leiden backend for the initial hierarchy.')
    if digest(args.input.read_bytes()) != SHA:
        raise ValueError('Unexpected SNAP YouTube input checksum')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    raw = np.loadtxt(args.input, dtype=np.int64)
    _, indices = np.unique(raw, return_inverse=True)
    edges = indices.reshape(raw.shape)
    del raw, indices
    n = int(edges.max()) + 1
    assert (n, len(edges)) == (1134890, 2987624) and edges.min() == 0
    assert (edges[:, 0] != edges[:, 1]).all() and len(np.unique(edges)) == n
    initial = adj(edges, n, 1)
    assert initial._nnz() == 2*len(edges)
    print('Building initial hierarchy', flush=True)
    levels, _ = compute_initial_partition(initial, 'youtube', 0, subcoms_depth=3)
    result = dict(source=SOURCE, input_sha256=SHA, n=n, m=len(edges), python=platform.python_version(),
                  platform=platform.system()+' '+platform.machine(),
                  versions={k:md.version(k) for k in ['numpy','torch','leidenalg','igraph']},
                  initial=[score(initial, y) for y in levels], draws=[])
    print(result, flush=True)
    partial = args.out / 'quality.partial.json'
    for seed in (1, 2, 3):
        selection = np.random.default_rng(seed).choice(len(edges), 299, replace=False)
        delta = adj(edges[selection], n, -1)
        row = dict(seed=seed, deleted_edge_indices=selection.tolist(), methods={})
        result['draws'].append(row)
        for r in (None,0,1,2):
            opt = Optimizer(initial, communities=levels.clone(), subcoms_depth=3)
            mask = opt.update_adj(delta)
            a = opt.adj
            assert a._nnz() == 2*(len(edges)-299)
            sig = digest(a.indices().numpy().tobytes())
            assert row.setdefault('snapshot_sha256', sig) == sig
            if r is None:
                y = Optimizer.canonicalize_partition(leidenalg_partition(a, init_partition=levels[0]))
                obs = score(a, y)
            else:
                b = opt.neighborhood(a, mask, step=r, is_symmetric=True)
                opt.run(b, collect_profile=True)
                assert opt.hierarchy_is_nested(opt.coms)
                obs = score(a, opt.coms[0])
                obs.update(neighborhood=int(b.sum()), levels=[{k:x[k] for k in
                           ['closure_vertices','contracted_nodes','contracted_edges']}
                           for x in opt.last_run_profile['levels']])
            row['methods']['full' if r is None else str(r)] = obs
            print(seed, r, obs, flush=True)
            del opt, a
        partial.write_text(json.dumps(result, indent=2)+'\n')
    partial.replace(args.out / 'quality.json')


if __name__ == '__main__':
    main()
