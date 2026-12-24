"""Paired, CPU-only initial states for the maintenance experiments.

Each method takes the first L rows of *one* four-level hierarchy. All
updates use the usual fine-to-coarse order, with row zero reported.
Recursive refinement changes the reported initial partition and therefore
requires its own full-graph control. The other two modes share row zero.
"""

from time import perf_counter

import leidenalg as la
import numpy as np
import torch

from baselines.leiden import sparse_tensor_to_igraph
from optimizer import Optimizer


MODES = ("standard", "multiscale", "recursive")


def _leiden(adj, seed, resolution=1.0):
    """Match baselines.leiden.leidenalg_partition with an explicit seed."""
    if not adj._nnz():
        return torch.arange(adj.size(0))
    graph = sparse_tensor_to_igraph(adj)
    options = dict(initial_membership=None, weights="weight", seed=seed, n_iterations=2)
    objective = la.ModularityVertexPartition
    if resolution != 1.0:
        objective = la.RBConfigurationVertexPartition
        options["resolution_parameter"] = resolution
    partition = la.find_partition(graph, objective, **options)
    return torch.tensor(partition.membership, dtype=torch.long)


def _coarsen(adj, fine, seed, resolution):
    # Rebuild from the original graph, including the mass on the diagonal.
    labels, inverse = torch.unique(fine, sorted=True, return_inverse=True)
    quotient = Optimizer._contract_coo(adj, torch.arange(len(fine)), inverse, len(labels))
    parent = _leiden(quotient, seed, resolution)
    return Optimizer.canonicalize_partition(parent[inverse])


def _refine(adj, parent, seed):
    """Apply Leiden separately to each nontrivial induced subgraph."""
    n = len(parent)
    labels = parent.numpy()
    vertices = np.argsort(labels, kind="stable")
    starts = np.r_[0, np.bincount(labels, minlength=n).cumsum()]
    local = np.empty(n, dtype=np.int64)
    local[vertices] = np.arange(n) - starts[labels[vertices]]

    # One pass over the original COO entries, then one stable sort. Within
    # each parent the local vertex IDs follow global order, so the selected
    # COO entries stay sorted and duplicate-free, including any self-loops.
    u, v = adj.indices().numpy()
    inside = np.flatnonzero(labels[u] == labels[v])
    owner = labels[u[inside]]
    edges = inside[np.argsort(owner, kind="stable")]
    offsets = np.r_[0, np.bincount(owner, minlength=n).cumsum()]
    endpoints = np.stack((local[u[edges]], local[v[edges]]))
    weights = adj.values().numpy()[edges]

    child = np.arange(n, dtype=np.int64)
    calls = 0
    for block in np.flatnonzero(np.diff(starts) > 1):
        ids = vertices[starts[block]:starts[block + 1]]
        lo, hi = offsets[block:block + 2]
        if lo == hi:
            continue  # Leave edgeless subgraphs as singletons.
        subgraph = torch.sparse_coo_tensor(
            torch.from_numpy(endpoints[:, lo:hi]), torch.from_numpy(weights[lo:hi]),
            (len(ids), len(ids)), is_coalesced=True,
        )
        raw = _leiden(subgraph, seed).numpy()
        calls += 1
        # Canonical labels belong to the original vertex set, even if every
        # detector returns the same local labels in different parents.
        _, first, inverse = np.unique(raw, return_index=True, return_inverse=True)
        child[ids] = ids[first][inverse]
    return torch.from_numpy(child), calls


def _validate(rows, initial, recursive):
    ids = torch.arange(rows.shape[1])
    if not torch.equal(rows[-1 if recursive else 0], initial):
        raise RuntimeError("Initial Leiden partition was changed")
    if (rows < 0).any() or (rows > ids).any() or not torch.equal(rows.gather(1, rows), rows):
        raise RuntimeError("Initial labels must identify the smallest vertex in each block")
    if not Optimizer.hierarchy_is_nested(rows):
        raise RuntimeError("Initial hierarchy is not nested in fine-to-coarse order")


def build(adj, seed, modes):
    """Return independent four-row matrices and JSON-compatible timing metadata.

    All lists except build_order are indexed by *stored* level. Initialization
    times cover graph construction, detector calls and label projection on CPU.
    They exclude input checks, export and validation. The shared first Leiden
    call is charged once per mode for standalone comparisons. Even L=1 in
    recursive mode requires the complete refinement down to the finest row.
    """
    modes = tuple(modes)
    if not modes or not set(modes).issubset(MODES) or len(set(modes)) != len(modes):
        raise ValueError(f"Choose distinct initializations from {MODES}")
    if adj.layout != torch.sparse_coo or adj.device.type != "cpu" or adj.dim() != 2 \
            or adj.sparse_dim() != 2 or adj.size(0) == 0 or adj.size(0) != adj.size(1):
        raise ValueError("Expected a nonempty square CPU COO adjacency matrix")
    adj = adj.coalesce()
    if not torch.isfinite(adj.values()).all() or (adj.values() <= 0).any():
        raise ValueError("Stored edge weights must be positive and finite")

    started = perf_counter()
    initial = Optimizer.canonicalize_partition(_leiden(adj, seed))
    first_s = perf_counter() - started
    matrices, metadata = {}, {}
    for mode in modes:
        recursive = mode == "recursive"
        resolution = [1.0, 0.5, 0.25, 0.125] if mode == "multiscale" else [1.0] * 4
        levels = [initial]
        costs = [first_s]
        calls = [int(adj._nnz() > 0)]
        for gamma in resolution[1:]:
            started = perf_counter()
            if recursive:
                row, count = _refine(adj, levels[-1], seed)
            else:
                row = _coarsen(adj, levels[-1], seed, gamma)
                count = int(adj._nnz() > 0)
            costs.append(perf_counter() - started)
            levels.append(row)
            calls.append(count)

        # Reverse the complete recursive construction exactly once, before
        # any prefix is taken. Reversing a shorter prefix would change C^0.
        order = [3, 2, 1, 0] if recursive else [0, 1, 2, 3]
        matrix = torch.stack([levels[i] for i in order])
        _validate(matrix, initial, recursive)
        total = sum(costs)
        matrices[mode] = matrix
        metadata[mode] = dict(
            order="fine_to_coarse", build_order=order,
            sizes=(matrix == torch.arange(len(initial))).sum(dim=1).tolist(),
            resolution=[resolution[i] for i in order],
            calls=[calls[i] for i in order], stage_s=[costs[i] for i in order],
            prefix_s=[total] * 4 if recursive else [sum(costs[:i + 1]) for i in order],
            total_s=total,
        )
    return matrices, metadata
