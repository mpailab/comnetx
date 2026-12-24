"""Offline checks for the initial states used in the depth/radius sweep."""

import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/paper"), str(ROOT / "src")]
import maintenance_init as init
from baselines.leiden import leidenalg_partition
from optimizer import Optimizer


def ring():
    # Interleave clique IDs, include one isolate, and give bridges less
    # weight than internal edges. This graph has several meaningful scales.
    a = torch.zeros(97, 97)
    for k in range(32):
        ids = k + 32 * torch.arange(3)
        a[ids[:, None], ids] = 2
        a[ids, ids] = 0
        a[k, (k + 1) % 32] = a[(k + 1) % 32, k] = 1
    return a.to_sparse()


def test_matches_official_public_initialization(monkeypatch):
    monkeypatch.setenv("COMNETX_PUBLIC_LEIDEN_ONLY", "1")
    # Keep this test independent of native bindings or stubs used elsewhere.
    for module in ("baselines.dgc", "launcher"):
        monkeypatch.setitem(sys.modules, module, None)
        sys.modules.pop(module)
    from launcher import compute_initial_partition

    adj = ring()
    expected, _ = compute_initial_partition(adj, "toy", 0, subcoms_depth=4)
    matrices, info = init.build(adj, 1, init.MODES)
    assert torch.equal(matrices["standard"], expected)
    assert torch.equal(matrices["multiscale"][0], expected[0])
    assert torch.equal(matrices["recursive"][-1], expected[0])
    assert info["multiscale"]["sizes"][-1] < info["multiscale"]["sizes"][0]
    assert info["recursive"]["sizes"][0] > info["recursive"]["sizes"][-1]
    assert info["multiscale"]["resolution"] == [1.0, 0.5, 0.25, 0.125]
    assert info["standard"]["resolution"] == info["recursive"]["resolution"] == [1.] * 4
    assert json.loads(json.dumps(info)) == info


def test_shared_prefixes_and_recursive_cost():
    adj = ring()
    matrices, info = init.build(adj, 5, init.MODES)
    vertices = torch.arange(len(adj))
    for mode, hierarchy in matrices.items():
        assert hierarchy.shape == (4, len(adj))
        assert hierarchy.dtype == torch.long and hierarchy.is_contiguous()
        assert hierarchy.device.type == "cpu"
        assert (hierarchy[:, -1] == len(adj) - 1).all()
        assert info[mode]["order"] == "fine_to_coarse"
        assert info[mode]["sizes"] == [len(row.unique()) for row in hierarchy]
        assert info[mode]["total_s"] == pytest.approx(sum(info[mode]["stage_s"]))
        for depth in (1, 2, 3, 4):
            opt = Optimizer(adj, communities=hierarchy[:depth], subcoms_depth=depth)
            assert torch.equal(opt.coms, hierarchy[:depth])
            assert Optimizer.hierarchy_is_nested(opt.coms)
            assert torch.all(opt.coms <= vertices)
            end = 4 if mode == "recursive" else depth
            assert info[mode]["prefix_s"][depth-1] == pytest.approx(sum(info[mode]["stage_s"][:end]))
        assert info[mode]["build_order"] == ([3, 2, 1, 0] if mode == "recursive" else [0, 1, 2, 3])
        assert info[mode]["stage_s"][info[mode]["build_order"][0]] == info["standard"]["stage_s"][0]
    another, _ = init.build(adj, 5, ["recursive"])
    assert set(another) == {"recursive"}
    assert torch.equal(matrices["recursive"], another["recursive"])
    matrices["standard"][0].fill_(0)
    assert torch.equal(matrices["multiscale"][0], another["recursive"][-1])


def test_recursive_matches_independent_induced_subgraphs():
    adj = ring()
    dense = adj.to_dense()
    matrices, _ = init.build(adj, 1, ["recursive"])
    hierarchy = matrices["recursive"]
    current = Optimizer.canonicalize_partition(leidenalg_partition(adj))
    for level in (2, 1, 0):
        child = torch.arange(len(current))
        for label in current.unique():
            vertices = torch.where(current == label)[0]
            block = dense[vertices][:, vertices].to_sparse()
            if block._nnz():
                raw = leidenalg_partition(block)
                child[vertices] = Optimizer.canonicalize_partition(raw, vertices)
        assert torch.equal(hierarchy[level], child)
        current = child


def test_parent_boundaries_loops_and_edgeless_groups():
    # Only cross-parent edges for {1, 4}, one isolated vertex and two
    # noncontiguous parents whose detector outputs both begin with label zero.
    u = torch.tensor([0, 2, 1, 4, 0, 3, 5])
    v = torch.tensor([2, 0, 0, 2, 0, 5, 3])
    adj = torch.sparse_coo_tensor(torch.stack((u, v)), torch.ones(len(u)), (7, 7)).coalesce()
    result, calls = init._refine(adj, torch.tensor([0, 1, 0, 3, 1, 3, 6]), 1)
    assert calls == 2
    assert result.tolist() == [0, 1, 0, 3, 4, 3, 6]


def test_validation_and_seed_propagation(monkeypatch):
    calls = []
    original = init.la.find_partition

    def observe(graph, objective, **options):
        calls.append((objective, options))
        return original(graph, objective, **options)

    monkeypatch.setattr(init.la, "find_partition", observe)
    _, meta = init.build(ring(), 4, init.MODES)
    assert len(calls) == sum(sum(item["calls"]) for item in meta.values()) - 2
    assert all(opts["seed"] == 4 and opts["n_iterations"] == 2 for _, opts in calls)
    assert [opts["resolution_parameter"] for obj, opts in calls
            if obj is init.la.RBConfigurationVertexPartition] == [0.5, 0.25, 0.125]
    for modes in ([], ["unknown"], ["standard"] * 2):
        with pytest.raises(ValueError):
            init.build(ring(), 1, modes)
    for adj in (torch.zeros(3, 3), torch.zeros(3, 2).to_sparse(), (-torch.eye(3)).to_sparse()):
        with pytest.raises(ValueError):
            init.build(adj, 1, ["standard"])
    empty = torch.zeros(4, 4).to_sparse()
    matrices, _ = init.build(empty, 1, init.MODES)
    assert all(torch.equal(m, torch.arange(4).repeat(4, 1)) for m in matrices.values())
