"""Reconstruct Figure 1 with integer weights and check it against ComNetX.

Vertex numbers in the drawing start at 1. Quotient indices start at 0.
The artwork uses only the Python standard library to reconstruct both
quotients from the graph and the two recorded Leiden partitions. Running
this file also checks both calls to the installed Leiden implementation.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


def groups_by_label(labels, vertices):
    groups = defaultdict(list)
    for v in vertices:
        groups[labels[v - 1]].append(v)
    return list(groups.values())


def example():
    """Return the input, both weighted quotient graphs, and the lifted labels."""
    vertices = range(1, 11)
    edges = [[1, 2], [1, 3], [2, 3], [3, 4], [3, 6], [5, 6],
             [6, 7], [6, 8], [7, 8], [8, 9], [8, 10], [9, 10]]
    insert = [4, 5, 2]
    prior = [[1]*4 + [5]*4 + [9]*2, [1]*4 + [5]*6]
    # Leiden communities, in zero-based quotient indices (leidenalg 0.12.0).
    partitions = [[[0, 1], [2, 3], [4, 5]], [[0], [1], [2, 3]]]
    changes = set(insert[:2])
    weighted = [(u, v, 1) for u, v in edges] + [tuple(insert)]
    neighborhood = changes | {w for u, v, _ in weighted
                              if changes.intersection((u, v)) for w in (u, v)}
    assert neighborhood == {3, 4, 5, 6}
    runs, lifted = [], []
    for level, labels in enumerate(prior):
        touched = {labels[v - 1] for v in neighborhood}
        region = [v for v in vertices if labels[v - 1] in touched]
        if level == 0:
            remaining = sorted(set(region) - neighborhood)
            atoms = sorted([[v] for v in neighborhood] + groups_by_label(prior[-1], remaining))
        else:
            atoms = groups_by_label(lifted[-1], region)
        index = {v: i for i, atom in enumerate(atoms) for v in atom}
        matrix = [[0]*len(atoms) for _ in atoms]
        for u, v, weight in weighted:
            if u in index and v in index:
                i, j = index[u], index[v]
                matrix[i][j] += weight
                matrix[j][i] += weight
        groups = partitions[level]
        assert sorted(i for group in groups for i in group) == list(range(len(atoms)))
        after = labels.copy()
        for group in groups:
            block = [v for i in group for v in atoms[i]]
            for v in block:
                after[v - 1] = min(block)
        lifted.append(after)
        runs.append(dict(region=region, atoms=atoms, matrix=matrix, groups=groups))
    assert lifted == [[1]*3 + [4]*2 + [6]*3 + [9]*2, [1]*3 + [4]*2 + [6]*5]
    return dict(edges=edges, insert=insert, S=sorted(changes), B=sorted(neighborhood),
                old=prior, result=lifted, runs=runs)


def check():
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    from optimizer import Optimizer

    data = example()
    a = torch.zeros(10, 10)
    for u, v in data['edges']:
        a[u-1, v-1] = a[v-1, u-1] = 1
    delta = torch.zeros_like(a)
    u, v, weight = data['insert']
    delta[u-1, v-1] = delta[v-1, u-1] = weight
    prior = torch.tensor(data['old']) - 1
    optimizer = Optimizer(a.to_sparse(), communities=prior.clone(), subcoms_depth=2)
    assert optimizer.hierarchy_is_nested(optimizer.coms)
    affected = optimizer.update_adj(delta.to_sparse())
    mask = optimizer.neighborhood(optimizer.adj, affected, 1)
    assert (torch.where(affected)[0]+1).tolist() == data['S']
    assert (torch.where(mask)[0]+1).tolist() == data['B']
    for row, run in zip(prior, data['runs']):
        closure = optimizer._community_closure(row, torch.where(mask)[0])
        assert (torch.where(closure)[0]+1).tolist() == run['region']

    calls = []
    detector = optimizer.local_algorithm

    def observe(adj, features, limited):
        run = data['runs'][len(calls)]
        assert torch.equal(adj.to_dense(), torch.tensor(run['matrix']))
        result = detector(adj, features, limited)
        groups = defaultdict(list)
        for i, label in enumerate(result.tolist()):
            groups[label].append(i)
        assert list(groups.values()) == run['groups']
        calls.append(result.tolist())
        return result

    optimizer.local_algorithm = observe
    optimizer.run(mask)
    assert len(calls) == 2 and optimizer.hierarchy_is_nested(optimizer.coms)
    assert (optimizer.coms + 1).tolist() == data['result']
    print('Figure 1 verified: affected vertices, regions, quotients, Leiden calls and lifts.', calls)
    return dict(data, detector_labels=calls)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Save both verified quotient graphs and labels')
    args = parser.parse_args()
    result = check()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as file:
            json.dump(result, file, indent=2)
            file.write('\n')
