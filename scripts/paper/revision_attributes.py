"""Controlled feature-only replay on Cora. Graph and class IDs stay fixed.

Example using the S2CAG environment and prepared Cora inputs:
python scripts/paper/revision_attributes.py OUTPUT_DIR --paths-config PATHS.json
"""
import argparse
from pathlib import Path
import json
import sys
import importlib.metadata as md
import platform
import os
import run_s2cag_pairs as pairs

# Hash the loaded tensors, not the compression or the file names.
CORA_INPUTS = {
    'adj': '9f8b0fd8b3deac00b3ea96408cde2120a4df7ab597458d713980bda276501e48',
    'features': 'f5223e03483643c0f171763e1d4db1dc124163ad086a952c344a28d7cb5d1a0a',
    'classes': 'a888b7d6ce81f4b6162ea6701f581514dc98aa38349f0393707a10beb54fc77f',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--paths-config', type=Path, default=Path('datasets-info/paths/cn69.json'))
    args = parser.parse_args()
    for name in pairs.THREAD_VARS:
        os.environ[name] = '1'
    cfg = dict(runtime=dict(cpu_threads=1, device='cpu', seed=1), comnetx=dict(depth=3))
    rt = pairs.runtime(cfg)
    torch, np, Opt = rt['torch'], rt['np'], rt['Optimizer']
    ds = rt['Dataset']('dyn_cora', args.paths_config)
    ds.load(batches_strategy='1', feature_mode='dataset')
    a = ds.adj.coalesce()
    assert a.shape == (2708,2708) and a._nnz() == 10556
    assert torch.equal(a.indices(),a.t().coalesce().indices())
    assert torch.equal(a.values(),a.t().coalesce().values())
    initial = pairs.make_hierarchy(a,cfg,rt)
    rng = np.random.default_rng(42)
    batches = torch.from_numpy(rng.choice(a.shape[0],50,replace=False).reshape(5,10))
    args.out.mkdir(parents=True,exist_ok=False)
    ys = {'initial':initial.numpy().copy()}
    def scores(y):
        assert y.numel() == len(ds.label)
        return dict(q=rt['Metrics'].modularity(a,y), nmi=rt['Metrics'].nmi(ds.label,y),
                    k=int(y.unique().numel()))
    out = dict(protocol='Undirected fixed Cora graph, disjoint row swaps in pairs within each batch',
               seed=42, batches=batches.tolist(), initial=scores(initial[0]),
               inputs={k:pairs.tensor_hash(t) for k,t in
                       [('adj',a),('features',ds.features),('classes',ds.label)]},
               versions={k:md.version(k) for k in ('numpy','torch','scipy','leidenalg','igraph','scikit-learn')},
               python=platform.python_version(), solver='sub', T=10, calls=5, depth=3, radius=1,
               sources={str(p):pairs.digest(pairs.ROOT / p) for p in [Path('src/optimizer.py'),Path('src/baselines/s2cag.py'),
               Path('baselines/S2CAG/src/func.py'), Path('baselines/S2CAG/src/utils_s2cag.py')]}, rows={})
    different = [key for key, sha in CORA_INPUTS.items() if out['inputs'][key] != sha]
    out['input_hash_mismatches'] = different
    if different:
        print('Warning: Cora tensor hashes differ from the original inputs for',
              ', '.join(different), 'Check array contents and dtypes before comparison.', file=sys.stderr)
    for mode in ('local','full'):
        for scenario in ('swaps','fixed'):
            key = mode+'_'+scenario
            opt = Opt(a,ds.features.clone(),communities=initial.clone(),subcoms_depth=3,
                      method='s2cag',baseline_iter=10)
            out['rows'][key] = []
            for t,ids in enumerate(batches):
                if scenario == 'swaps':
                    partner = ids.reshape(-1,2).flip(1).flatten()
                    assert (opt.features[ids] != opt.features[partner]).any(1).all()
                    opt.features[ids] = opt.features[partner]
                data = dict(batch=t+1,x_sha256=pairs.tensor_hash(opt.features))
                if mode == 'local':
                    affected = torch.zeros(len(ds.label),dtype=torch.bool)
                    affected[ids] = True
                    b = opt.neighborhood(a,affected,1,is_symmetric=True)
                    u = opt._community_closure(opt.coms[0],torch.where(b)[0])
                    previous = opt.coms[0].clone()
                    opt.run(b,collect_profile=True)
                    assert torch.equal(previous[~u],opt.coms[0,~u]) and Opt.hierarchy_is_nested(opt.coms)
                    data.update(b=int(b.sum()), region=int(u.sum()),
                                k0=opt.last_run_profile['levels'][0]['contracted_nodes'])
                else:
                    y = opt.local_algorithm(a,opt.features,labels=opt.coms[0])
                    opt.set_communities(y.unsqueeze(0),replace_subcoms_depth=True)
                data.update(scores(opt.coms[0]))
                out['rows'][key].append(data)
                ys[f'{key}_{t}'] = opt.coms[0].numpy().copy()
                print(key,data,flush=True)
    for t in range(5):
        for scenario in ('swaps','fixed'):
            assert out['rows']['full_'+scenario][t]['x_sha256'] == out['rows']['local_'+scenario][t]['x_sha256']
        for mode in ('full','local'):
            out['rows'][mode+'_swaps'][t]['same_partition_as_fixed'] = bool(np.array_equal(
                ys[f'{mode}_swaps_{t}'],ys[f'{mode}_fixed_{t}']))
    np.savez_compressed(args.out/'partitions.npz',**ys)
    out['partitions_sha256'] = pairs.digest(args.out/'partitions.npz')
    (args.out/'quality.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__=='__main__':
    main()
