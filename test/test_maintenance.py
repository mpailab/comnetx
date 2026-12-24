"""Check the launch plan, real optimizer trajectories, resume and archive integrity."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/paper"), str(ROOT / "src")]
import maintenance as m
import maintenance_run as runner
from maintenance_data import _hash


def test_plan():
    groups = m.plan(m.ALL, range(1, 6))
    assert m.count(groups) == (1128, 13902)
    assert len({g["name"] for g in groups}) == len(groups) == 43
    ids = [spec["id"] for g in groups for spec in g.get("runs", [])]
    assert len(ids) == len(set(ids)) == 1120
    for group in groups:
        runs = group.get("runs", [])
        if group.get("detector") == "s2cag":
            assert runs[-1]["kind"] == "matched_k"
            assert any((s["L"], s["r"]) == m.REF for s in runs[:-1])
        if group["dataset"] in m.data.DATASETS and group["detector"] == "leiden":
            assert len(runs) == 35
            assert sorted(r["init"] for r in runs if r["kind"] == "full") == ["recursive", "standard"]
            for mode in ("standard", "recursive", "multiscale"):
                grid = {(s["L"], s["r"]) for s in runs if s["kind"] == "local"
                        and (s["init"] == mode or
                             (mode == "multiscale" and s["L"] == 1 and s["init"] == "standard"))}
                assert grid == set(m.GRID)


def test_real_trajectory_and_archive(tmp_path):
    # Two triangles in different communities. Their parent groups them together.
    adj = torch.block_diag(*[torch.ones(3, 3) - torch.eye(3)] * 2).to_sparse()
    delta = torch.zeros(6, 6)
    delta[2, 3] = delta[3, 2] = 1
    batches = [adj] + [delta.to_sparse()] * 10
    init = torch.tensor([[0, 0, 0, 3, 3, 3], [0] * 6])
    meta = dict(dataset="toy", protocol="999:10", n=6, updates=10, label_sha256=None,
                batch_sha256=[_hash(batch) for batch in batches])
    group = m.panel("dyn_acm", "leiden", "none", 1)
    group["runs"] = [s for s in group["runs"] if s["init"] == "standard"
                     and (s["kind"] == "full" or (s["L"], s["r"]) == (2, 0))]
    def prepare(path):
        np.savez_compressed(path / "hierarchies.npz", standard=init.numpy())
        m.write_json(path / "inputs.json", dict(stream=meta, seed=1))
    m.commit_result(m.init_folder(tmp_path, group), prepare)
    m.check_stream(tmp_path, group["dataset"], meta)
    with pytest.raises(ValueError, match="across seeds"):
        m.check_stream(tmp_path, group["dataset"], dict(meta, label_sha256="changed"))
    for spec in group["runs"]:
        m.commit_result(m.run_folder(tmp_path, spec), lambda folder: runner.measure(
            spec, (batches, None, meta), init, 1, None, "cpu", folder))
    runs, complete, folders = m.collect(tmp_path, [group])
    assert complete == {group["name"]}
    local = next(r for r in runs if r["kind"] == "local")
    row = local["rows"][0]
    assert (row["B"], row["U"], row["k0"], row["k_fine"]) == (2, 6, 3, 4)
    state = dict(status="complete")
    m.write_json(tmp_path / "campaign.json", state)
    m.pack(tmp_path, state, runs, folders)
    with ZipFile(tmp_path.with_name(tmp_path.name + ".zip")) as z:
        assert z.testzip() is None and len(z.read("steps.csv").splitlines()) == 21
        assert len(z.read("pareto.csv").splitlines()) == 1
        assert "SHA256SUMS" in z.namelist()
    path = m.run_folder(tmp_path, local) / "changes.npz"
    with pytest.raises(ValueError, match="Reconstruction"):
        runner.verify_transitions(path, init, [dict(row, hierarchy_sha256="wrong")])
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed file"):
        m.collect(tmp_path, [group])


def test_interrupted_result_never_counts_as_done(tmp_path):
    target = tmp_path / "runs" / "interrupted"
    def partial(path):
        (path / "run.json").write_text("{}")
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        m.commit_result(target, partial)
    assert not target.exists()
    state = dict(status="partial")
    m.write_json(tmp_path / "campaign.json", state)
    m.pack(tmp_path, state, [], set())
    assert tmp_path.with_name(tmp_path.name + "-partial.zip").exists()
    assert not tmp_path.with_name(tmp_path.name + ".zip").exists()


def test_periodic_uses_the_previous_partition_and_counts_extra_calls(tmp_path):
    adj = torch.block_diag(*[torch.ones(3, 3) - torch.eye(3)] * 2).to_sparse()
    increment = torch.zeros(6, 6)
    increment[2, 3] = increment[3, 2] = 1
    batches = [adj] + [increment.to_sparse()] * 26
    init = torch.tensor([[0, 0, 0, 3, 3, 3]])
    meta = dict(dataset="pubmed-long", protocol="9:500", n=6, updates=26, label_sha256=None,
                batch_sha256=[_hash(batch) for batch in batches])
    group = m.plan(["pubmed-long"], [1])[0]
    specs = [s for s in group["runs"] if s["kind"] == "full" or s["interval"] == 25]
    assert len(specs) == 2
    runs = []
    for spec in specs:
        folder = tmp_path / spec["kind"]
        folder.mkdir()
        runs.append(runner.measure(spec, (batches, None, meta), init, 0, None, "cpu", folder))
    totals = m.tables.summarize(tmp_path, runs)
    periodic = next(t for t in totals if t["kind"] == "periodic")
    assert periodic["checks"] == 1 and periodic["full_id"] and periodic["speedup_with_apply"] > 0
    local = next(r for r in runs if r["kind"] == "periodic")
    assert [row["step"] for row in local["rows"] if "accepted" in row] == [25]
    row = local["rows"][24]
    assert row["Q"] == pytest.approx(max(row["local_Q"], row["candidate_Q"]))
    row["accepted"] = not row["accepted"]
    with pytest.raises(ValueError, match="invalid decision"):
        m.tables.summarize(tmp_path, runs)
