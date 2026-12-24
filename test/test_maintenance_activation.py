"""Offline tests of expanding SNAP windows and singleton initialization."""
from datetime import date, timedelta
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def activation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts/paper"))
    monkeypatch.setenv("COMNETX_PUBLIC_LEIDEN_ONLY", "1")
    for name in ("maintenance_activation", "revision_streams", "baselines.dgc", "launcher"):
        monkeypatch.setitem(sys.modules, name, None)
        sys.modules.pop(name)
    return importlib.import_module("maintenance_activation")


def test_same_update_as_preallocated_singletons(activation):
    s = activation.streams
    # Old vertex 2 becomes isolated. Vertex 3 first arrives as an endpoint.
    small = s.sparse(3, np.array([1, 2]))
    padded = s.sparse(4, np.array([1, 2]))
    delta = s.sparse(4, np.array([7]), np.array([2]))
    target = np.array([1, 7])
    for radius, levels in ((None, 1), (1, 3)):
        initial = torch.tensor([[0, 0, 2], [0, 0, 2], [0, 0, 0]])[:levels]
        seed = torch.cat((initial, torch.full((levels, 1), 3)), dim=1)
        def model(a, h):
            return s.Optimizer(a, communities=h, subcoms_depth=levels, use_coo_quotient=True)
        grow = model(small, initial.clone())
        fixed = model(padded, seed.clone())
        activation._grow(grow, 4)
        assert torch.equal(grow.coms, fixed.coms)
        assert torch.equal(grow.features, fixed.features)
        for opt in (grow, fixed):
            s.update(opt, delta, radius, target, opt.coms.clone())
        assert torch.equal(grow.coms, fixed.coms)
        assert grow.nodes_num == 4 and not (grow.adj.indices() == 2).any()
        activation._grow(grow, 4)
        with pytest.raises(ValueError):
            activation._grow(grow, 3)


def test_arrival_order_and_expiration(activation):
    s = activation.streams
    end = date(2014, 2, 21)
    first = s.stamp(end - timedelta(days=s.STEPS))
    raw = np.array([
        [2, 9, first - s.DAY * s.WINDOW],  # expires on day one
        [5, 9, first - 1],
        [5, 9, first],                     # repeated interaction
        [10, 1, first],                    # sort new vertices within the day
        [4, 5, first + 1],
        [2, 9, first + s.DAY],             # reappears, no new vertex
        [0, 1, first + s.DAY],
        [3, 3, first + s.DAY],             # self loops ignored
        [9, 3, s.stamp(end)],              # upper bound is exclusive
    ])
    info, order, _, steps = activation._prepare(raw, end)
    assert order.tolist() == [2, 5, 9, 1, 4, 10, 0]
    assert info["initial_active"] == 3
    day1, day2 = steps[0][2], steps[1][2]
    assert day1["activated"] == 3 and day1["deleted"] == 1 and day1["inserted"] == 2
    assert day2["activated"] == day2["first_ever"] == 1
    assert [int(batch.shape[0]) for batch, _, _ in steps] == [6] + [7] * (s.STEPS - 1)
    assert steps[2][2]["activated"] == 0
