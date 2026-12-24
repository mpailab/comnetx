"""Small, offline fixtures for the 999:10 maintenance input contracts."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/paper"))
sys.path.insert(0, str(ROOT / "src"))
import maintenance_data as data
from datasets import Dataset


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "OFFLINE", tmp_path / "offline")
    path = tmp_path / "paths.json"
    path.write_text(json.dumps({"dynamic": dict.fromkeys(("tgc", "dyn_attr", "konect"), str(tmp_path))}))
    return path


def check_reference(graph, paths, result):
    actual, truth, meta = result
    ds = Dataset(graph, paths_config=paths)
    ds.load(batches_strategy="999:10")
    if ds.is_directed:
        ds._force_undirected()
    expected = ds.adj.coalesce()
    assert len(actual) == len(expected)
    assert all(a.device.type == "cpu" and a.is_coalesced() for a in actual)
    for i, batch in enumerate(actual):
        ref = expected[i].coalesce().float()
        assert torch.equal(ref.indices(), batch.indices())
        assert torch.equal(ref.values(), batch.values())
        assert meta["batch_sha256"][i] == data._hash(ref)
    assert (truth is None and ds.label is None) or torch.equal(truth, ds.label)


def test_citeseer_keeps_only_nonempty_updates(config, monkeypatch):
    name = "dyn_citeseer"
    graph, features = data.input_files(name, config)
    assert graph.name == "dynamic_citeseer-1000_batches.npz"
    graph.parent.mkdir()
    # The same pair appears in both directions and in separate increments.
    edges = np.array([[0, 1, 0, 1, 1, 2, 2, 0, 0, 1], [1, 2, 1, 0, 2, 1, 0, 2, 1, 0]])
    np.savez(graph, indices=edges, values=np.ones(10, dtype="float32"),
             batch_indices=np.array([0, 998] + [999] * 8), is_directed=[False])
    np.savez(features, labels=np.array([0, 1, 0]))
    monkeypatch.setitem(data.GRAPHS, name, (3, 10, 2))
    result = data.load_stream(name, config)
    check_reference(name, config, result)
    batches, truth, meta = result
    assert meta["updates"] == 8 and meta["records"] == [2] + [1] * 8
    assert meta["classes"] == 2 and meta["label_sha256"] == data._hash(truth)
    assert meta["records"][0] == 2 and sum(b.values().sum().item() for b in batches) == 20
    assert len(meta["inputs"]) == 2


def test_symmetrized_tgc_with_and_without_labels(config, monkeypatch):
    name = "arxivlarge-sym"
    graph, = data.input_files(name, config)
    assert graph.name == "arxivlarge_coo_adj-1000_batches.joblib"
    graph.parent.mkdir()
    t = [0, 998] + [999] * 13
    indices = np.array([t, [0, 1, 2] * 5, [1, 2, 0] * 5])
    joblib.dump(dict(indices=indices, values=np.ones(15), shape=(1000, 3, 3)), graph)
    monkeypatch.setitem(data.GRAPHS, name, (3, 15, None))
    # The fixture overrides graph size only. As for the real large graph,
    # a missing reference file should not prevent a modularity comparison.
    monkeypatch.setattr(data, "DATASETS", tuple(g for g in data.DATASETS if g != name))
    assert not data.missing_inputs(name, config)
    _, truth, meta = data.load_stream(name, config)
    assert truth is None and meta["classes"] is None and meta["label_status"] == "missing"
    assert meta["records"] == [2, 2, 2, 2] + [1] * 7
    np.save(graph.parent / "arxivlarge_label.npy", np.array([3, 4, 3]))
    result = data.load_stream(name, config)
    assert result[2]["label_status"] == "available"
    assert len(result[2]["inputs"]) == 2
    check_reference("arxivlarge", config, result)
    for sentinel in (0, -1):
        np.save(graph.parent / "arxivlarge_label.npy", np.full(3, sentinel))
        _, truth, meta = data.load_stream(name, config)
        assert truth is None and meta["classes"] is None
        assert meta["label_status"] == f"placeholder_{sentinel}"
    # One-based vertex IDs and labels that are already aligned to the n vertices.
    indices[1:] += 1
    t, u, v = indices
    _, truth, _ = data._build(name, (u, v, np.ones(15), t, np.array([2, 1, 0])), 3, 15, None)
    assert truth.tolist() == [2, 1, 0]


@pytest.mark.parametrize("start", [0, 1])
def test_konect_weighted_bins_and_vertex_offsets(config, start):
    name = "dblp_coauthor"
    path, = data.input_files(name, config)
    assert path.name == "out.dblp_coauthor.1000_batches"
    path.parent.mkdir()
    t = np.array([0, 997] + [999] * 10)
    rows = np.stack(([2, 3, 4] * 4, [3, 4, 2] * 4, np.arange(1, 13), t + start), axis=1)
    np.savetxt(path, rows, fmt="%d", header="3 12", comments="")
    result = data._build(name, data._records(name, [path]), 3, 12, None)
    batches, labels, meta = result
    assert meta["vertex_offset"] == 2 and meta["bin_offset"] == start
    assert labels is None and meta["label_status"] == "unlabeled"
    assert sum(a.values().sum().item() for a in batches) == 2 * sum(range(1, 13))
    # Dataset.get_dynamic_adj expects zero-based bins and normalizes node IDs.
    # Compare the one-based fixture after explicitly converting its bin IDs.
    rows[:, -1] -= start
    np.savetxt(path, rows, fmt="%d", header="3 12", comments="")
    check_reference(name, config, result)


def test_refuse_incomplete_or_mixed_bins(config):
    path, = data.input_files("hyves", config)
    path.parent.mkdir()
    path.write_text("3 50\n0 1 1 0\n1 2 1 999\n")
    with pytest.raises(ValueError, match="header"):
        data._records("hyves", [path])
    bad = tuple(map(np.asarray, ([0, 1], [1, 2], [1, 1], [0, 1000]))) + (None,)
    with pytest.raises(ValueError, match="range"):
        data._build("hyves", bad, 3, 2, None)


def test_select_complete_source_or_report_missing_files(config):
    first, second = data.input_files("dyn_cora", config)
    first.parent.mkdir()
    first.touch()
    assert data.missing_inputs("dyn_cora", config) == [str(second)]
    offline = data.OFFLINE / "dyn_cora"
    offline.mkdir(parents=True)
    (offline / second.name).touch()
    assert data.missing_inputs("dyn_cora", config) == [str(second)]
    (offline / first.name).touch()
    assert {p.parent for p in data.input_files("dyn_cora", config)} == {offline}
    second.touch()
    assert data.input_files("dyn_cora", config) == [first, second]
    config.write_text(json.dumps({"static": {"konect": str(config.parent)}}))
    assert data.input_files("hyves", config) == [config.parent / "hyves/out.hyves.1000_batches"]
    with pytest.raises(ValueError, match="Unknown"):
        data.input_files("arxivlarge", config)
