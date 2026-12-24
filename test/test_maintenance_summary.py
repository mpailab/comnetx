"""Check matching, partial coverage and both timing conventions on tiny artificial runs."""
import csv
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/paper"))
from maintenance_summary import summarize


def read(folder, name="results"):
    with (folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def run(name, kind="local", init="standard", L=3, r=1, labels=True, seed=1, features="none"):
    rows = []
    for i in (1, 2):
        row = dict(step=i, Q=0.5, frozen_Q=0.3, groups=3, label_sha256=f"{name}-{i}",
                   NMI=0.25 if labels else None, frozen_NMI=0.2 if labels else None,
                   time_s=1.0, conversion_s=0.5, processing_s=1.5, apply_s=0.5)
        if kind == "local":
            row.update(B=1, U=5, k0=2, k_fine=2 + (L > 1 and i == 2), distinct_levels=L)
        if features != "none":
            row["requested_k"] = i + 1
        rows.append(row)
    return dict(id=name, dataset="graph", protocol="999:10",
                detector="s2cag" if features != "none" else "leiden",
                features=features, seed=seed, init=init, n=10, kind=kind, rows=rows,
                L=L if kind == "local" else None, r=r if kind == "local" else None,
                initial_sha256="fine" if init == "recursive" else "shared",
                stream_sha256="graph-hash", init_s=1.0)


def grid(mode, **kwargs):
    return [run(f"{mode}-{depth}-{radius}", init=mode, L=depth, r=radius, **kwargs)
            for depth in range(1 if mode != "multiscale" else 2, 5) for radius in range(3)]


def test_controls_scores_and_ratios(tmp_path):
    full, recursive = run("full", "full"), run("recursive-full", "full", "recursive")
    full["rows"][0].update(Q=0.7, NMI=0.3, time_s=3, processing_s=3.5)
    full["rows"][1].update(Q=0.2, NMI=0.45, time_s=5, processing_s=5.5)
    local = run("multi", init="multiscale")
    local["rows"][1].update(time_s=2, processing_s=2.5)
    summarize(tmp_path, [local, full, recursive, run("rec", init="recursive")])
    table = {row["id"]: row for row in read(tmp_path)}
    m = table["multi"]
    assert m["full_id"] == "full" and table["rec"]["full_id"] == "recursive-full"
    assert not table["full"]["full_id"] and not table["full"]["delta_Q"]
    assert float(table["rec"]["delta_Q"]) == 0
    assert float(m["delta_Q"]) == pytest.approx(0.3)
    assert float(m["delta_NMI"]) == pytest.approx(-0.2)
    assert float(m["delta_Q_frozen"]) == pytest.approx(0.2)
    assert float(m["delta_NMI_frozen"]) == pytest.approx(0.05)
    assert float(m["max_Q_loss"]) == pytest.approx(0.2)
    assert float(m["max_abs_Q_gap"]) == pytest.approx(0.3)
    assert float(m["speedup_vs_full"]) == pytest.approx(8 / 3)
    assert float(m["speedup_with_conversion"]) == pytest.approx(9 / 4)
    assert float(m["speedup_with_apply"]) == pytest.approx(10 / 5)
    assert m["steps_fewer_atoms"] == "1" and float(m["mean_U_fraction"]) == 0.5
    steps = [row for row in read(tmp_path, "steps") if row["id"] == "multi"]
    assert [float(row["delta_Q"]) for row in steps] == pytest.approx([-0.2, 0.3])
    assert float(steps[0]["k0_fraction"]) == 0.2


def test_absent_labels_missing_pairs_and_empty_archive(tmp_path):
    summarize(tmp_path, [run("single", labels=False), run("other", "full", seed=2)])
    single = next(row for row in read(tmp_path) if row["id"] == "single")
    for key in ("NMI", "delta_NMI", "delta_NMI_frozen", "delta_Q", "full_id", "speedup_vs_full"):
        assert single[key] == ""
    assert not read(tmp_path, "pareto")
    summarize(tmp_path, [run("single", labels=False), run("full", "full", labels=False)])
    assert not any(row["delta_NMI"] for row in read(tmp_path))
    summarize(tmp_path, [])
    assert all(read(tmp_path, name) == [] for name in ("results", "steps", "pareto"))


def test_shared_l1_and_two_frontiers_without_duplicate_results(tmp_path):
    primary, multi, recursive = grid("standard"), grid("multiscale"), grid("recursive")
    # Equal Q. A is quicker without conversion, B with conversion.
    for step in primary[0]["rows"]:
        step.update(time_s=0.5, conversion_s=2.0, processing_s=2.5)
    for step in primary[1]["rows"]:
        step.update(time_s=0.75, conversion_s=0.25, processing_s=1.0)
    summarize(tmp_path, primary)
    front = read(tmp_path, "pareto")
    assert [(r["grid_init"], r["id"], r["pareto_Q_time"], r["pareto_Q_processing"])
            for r in front] == [("standard", "standard-1-0", "1", "0"),
                                 ("standard", "standard-1-1", "0", "1")]
    summarize(tmp_path, primary + multi + recursive[:-1])
    assert len(read(tmp_path)) == 32
    front = read(tmp_path, "pareto")
    assert len(front) == 4 and all(row["init"] == "standard" for row in front)
    assert {row["grid_init"] for row in front} == {"standard", "multiscale"}
    summarize(tmp_path, primary[:3] + multi + recursive)
    front = read(tmp_path, "pareto")
    assert sum(row["grid_init"] == "multiscale" for row in front) == 2
    assert sum(row["grid_init"] == "recursive" for row in front) == 12  # exact ties
    assert not any(row["grid_init"] == "standard" for row in front)


def test_partial_grids_never_pool_features_seeds_or_initializations(tmp_path):
    summarize(tmp_path, grid("standard")[:6] + grid("standard", seed=2)[6:]
              + grid("multiscale", features="dataset") + grid("recursive", features="dataset")[:3])
    assert not read(tmp_path, "pareto")


def test_requested_k_and_quality_only_comparison(tmp_path):
    matched = run("control", "matched_k", features="random")
    matched["rows"][-1].update(Q=0.35, NMI=0.27)
    results = [matched, run("local", features="random"), run("other", features="random", L=1)]
    summarize(tmp_path, results)
    records = {row["id"]: row for row in read(tmp_path)}
    local = records["local"]
    assert local["matched_k_id"] == "control"
    assert float(local["delta_Q_matched_k"]) == pytest.approx(0.15)
    assert float(local["delta_NMI_matched_k"]) == pytest.approx(-0.02)
    assert not local["speedup_vs_full"] and not local["delta_Q"]
    assert not records["other"]["delta_Q_matched_k"]
    assert (local["first_requested_k"], local["final_requested_k"]) == ("2", "3")
    assert [s["requested_k"] for s in read(tmp_path, "steps") if s["id"] == "local"] == ["2", "3"]
    matched["rows"][0]["requested_k"] = 4
    with pytest.raises(ValueError, match="requested_k"):
        summarize(tmp_path, results)


@pytest.mark.parametrize("key", ["initial_sha256", "stream_sha256", "feature_sha256",
                                 "label_sha256", "n", "rows"])
def test_reject_mismatched_pairs(tmp_path, key):
    full = run("full", "full")
    full[key] = {"n": 11, "rows": full["rows"][:1]}.get(key, "other")
    with pytest.raises(ValueError):
        summarize(tmp_path, [run("local"), full])


def test_reject_mixed_labels_duplicate_settings_and_invalid_measurements(tmp_path):
    with pytest.raises(ValueError, match="NMI"):
        summarize(tmp_path, [run("local"), run("full", "full", labels=False)])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(tmp_path, [run("local"), run("duplicate")])
    for key, value in [("step", 2), ("Q", float("nan")), ("time_s", 0), ("k0", 8)]:
        record = run("local")
        record["rows"][0][key] = value
        with pytest.raises(ValueError):
            summarize(tmp_path, [record])
