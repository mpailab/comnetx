"""Campaign integrity and Pareto tests, using small fixtures without GPU data."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper"))
import revision_growth as grid
import revision_server as server


def test_plan():
    jobs = server.plan("growth")
    assert len(set(jobs)) == len(jobs) == 156
    assert len([j for j in jobs if j.endswith("-full")]) == 12
    assert sum(grid.PLAN[j][1] for j in jobs) == 8580
    assert server.plan("all") == jobs + server.plan("m5")
    assert server.plan("all")[-3:] == ["atoms", "verify", "youtube"]
    for q in (10, 100):
        for dataset in grid.GRAPHS:
            variants = [j for j in jobs if grid.PLAN[j][:2] == (dataset, q)]
            assert len(variants) == 13
            assert all(grid._settings(j)["loader_key"] == str(q) for j in variants)
            assert all(grid._settings(j)["protocol"] == f"0:{q}" for j in variants)
            for j in variants:
                expected = None if j.endswith("-full") else "coo_endpoint_sum"
                assert grid._settings(j)["quotient"] == expected
            assert f"{dataset}-{q}-L3-r1" in variants


def sample(job, elapsed=2.0, q=.5, nmi=.3):
    count = grid.PLAN[job][1]
    records = [dict(modularity=q, time=elapsed, conversion_s=1., processing_s=elapsed+1.) for _ in range(count)]
    records[-1].update({"Final modularity": q, "NMI": nmi})
    return dict(job_id=job, settings=grid._settings(job), inputs={"a": "0"*64, "b": "1"*64},
                runtime=dict(device="cpu", host="host", versions={"torch": "2"}),
                records=records, summary=grid._metrics(records, count))


def test_frontiers_require_complete_grids_and_use_unrounded_quality(tmp_path):
    def save(job, *values):
        server.write_json(tmp_path / f"{job}.json", sample(job, *values))
    save("dyn_cora-10-full", 3., .8)
    save("dyn_cora-10-L1-r0", 1., .5)
    save("dyn_cora-10-L2-r1", 1., .5)
    save("dyn_cora-10-L3-r1", 2., .5000001)
    assert all("pareto_Q_time" not in r for r in grid.summarize(tmp_path))
    for job in grid.jobs():
        if job.startswith("dyn_cora-10-") and not (tmp_path / f"{job}.json").exists():
            save(job)
    rows = {r["job_id"]: r for r in grid.summarize(tmp_path)}
    assert len(rows) == 13
    assert {j for j, r in rows.items() if r.get("pareto_Q_time")} == {
        "dyn_cora-10-L1-r0", "dyn_cora-10-L2-r1", "dyn_cora-10-L3-r1"}
    r = rows["dyn_cora-10-L3-r1"]
    assert r["speedup_vs_full"] == 1.5 and r["delta_Q"] < 0 and not r["pareto_NMI_time"]
    assert r["speedup_with_conversion"] == pytest.approx(4/3) and r["pareto_Q_processing"]
    assert len((tmp_path / "pareto.csv").read_text().splitlines()) == 4
    changed = sample("dyn_cora-10-L4-r1")
    changed["runtime"]["host"] = "other"
    server.write_json(tmp_path / "dyn_cora-10-L4-r1.json", changed)
    with pytest.raises(ValueError, match="incompatible"):
        grid.summarize(tmp_path)


def test_reject_invalid_raw_measurements():
    job = "arxivmath-100-L4-r2"
    record = sample(job)
    grid.validate(record, job)
    record["records"][3]["time"] = float("nan")
    with pytest.raises(ValueError):
        grid.validate(record, job)
    record["records"].pop(3)
    with pytest.raises(ValueError, match="100 timed"):
        grid.validate(record, job)


def test_reject_changed_snap(tmp_path):
    f = tmp_path / next(iter(server.SNAP))
    f.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Wrong input"):
        server.prepare_snap(tmp_path)
    assert f.read_bytes() == b"invalid"


def test_resume_and_corruption(tmp_path):
    config = {"jobs": ["example"], "only": "m5"}
    state = server.open_campaign(tmp_path, config)
    (tmp_path / "logs").mkdir()
    log = tmp_path / "logs/example.log"
    log.write_text("done")
    f = tmp_path / "example.json"
    f.write_text("{}")
    state["completed"]["example"] = {"files": {f.name: server.digest(f)}}
    server.write_json(tmp_path / "campaign.json", state)
    assert server.open_campaign(tmp_path, config) == state
    with pytest.raises(ValueError, match="changed"):
        server.open_campaign(tmp_path, dict(config, only="growth"))
    server.pack(tmp_path, state)
    with ZipFile(tmp_path.with_name(tmp_path.name + ".zip")) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {"logs/example.log", "campaign.json", "example.json", "SHA256SUMS"}
    f.write_text("corrupted")
    with pytest.raises(ValueError, match="Changed or missing"):
        server.open_campaign(tmp_path, config)


def test_resume_requires_same_host_gpu_and_sources(tmp_path):
    env = dict(host="cn36.sc.test", device="cuda", gpu="model", gpu_memory_bytes=1024)
    config = dict(environment=env, jobs=[], sources={"optimizer.py": "old"})
    server.open_campaign(tmp_path, config)
    for field, value, message in [
        ("host", "cn08.sc.test", "--slurm --node cn36"),
        ("gpu", "other", "environment: gpu"),
        ("gpu_memory_bytes", 512, "environment: gpu_memory_bytes"),
    ]:
        with pytest.raises(ValueError, match=message):
            server.open_campaign(tmp_path, dict(config, environment={**env, field: value}))
    with pytest.raises(ValueError, match="sources"):
        server.open_campaign(tmp_path, dict(config, sources={"optimizer.py": "new"}))
    assert server.read_json(tmp_path / "campaign.json")["config"] == config


def test_runner_resumes_only_unfinished_tasks(monkeypatch, tmp_path):
    out = tmp_path / "campaign"
    out.mkdir()
    paths = tmp_path / "paths.json"
    paths.write_text("{}")
    config = dict(jobs=["example", "profile"], only="m5", snap={}, inputs={}, sources={},
                  paths_sha256=server.digest(paths))
    args = SimpleNamespace(output_dir=out, only="m5", paths_config=paths)
    monkeypatch.setattr(server, "identity", lambda _: config)
    monkeypatch.setattr(server, "sources", lambda: {})
    monkeypatch.setattr(server, "input_files", lambda *args: [])
    calls = []

    def execute(job, args, state, lock, recovering):
        calls.append((job, recovering))
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        (out / "logs").mkdir(exist_ok=True)
        (out / "logs" / (job + ".log")).write_text("ok")
        f = out / (job + ".json")
        f.write_text("{}")
        return {"files": {f.name: server.digest(f)}, "wall_seconds": 1}

    monkeypatch.setattr(server, "execute", execute)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(RuntimeError, match="interrupted"):
        server.run(args, None)
    assert not (tmp_path / "campaign.zip").exists()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    server.run(args, None)
    server.run(args, None)
    assert calls == [("example", False), ("profile", False), ("profile", True)]
    with ZipFile(tmp_path / "campaign.zip") as archive:
        state = json.loads(archive.read("campaign.json"))
        assert state["status"] == "complete"
        assert [(a["visible"], a["completed_before"]) for a in state["allocations"]] == [
            ("1", 0), ("3", 1)]


def test_shell_help(tmp_path):
    result = subprocess.run(["bash", ROOT / "scripts/paper/run_revision.sh", "--help"],
                            cwd=tmp_path, check=True, capture_output=True, text=True)
    assert "--only {all,growth,m5}" in result.stdout


def test_cuda_timer_boundaries_without_gpu(monkeypatch):
    """Use a fake CUDA device to check the order of synchronization and timing."""
    import importlib.util
    import torch
    import types

    monkeypatch.syspath_prepend(str(ROOT / "src"))
    monkeypatch.setitem(sys.modules, "baselines.dgc", SimpleNamespace(create_leiden=None))
    spec = importlib.util.spec_from_file_location("timing_launcher", ROOT / "src/launcher.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    events = []

    class FakeOpt:
        def __init__(self, *args, **kwargs):
            self.coms = torch.zeros((1, 2), dtype=torch.long)
            self.conversion_time = 0.

        def runtime_device(self):
            return torch.device("cuda")

        def runtime_adj(self):
            return None

        def runtime_features(self):
            return None

        def local_algorithm(self, *args, **kwargs):
            events.append("detector")
            self.conversion_time += .25
            return self.coms[0]

        def set_communities(self, communities, **kwargs):
            events.append("store")

        def modularity(self, directed):
            events.append("score")
            return .5

    monkeypatch.setattr(launcher, "Optimizer", FakeOpt)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    clock = iter([7., 8.])
    monkeypatch.setattr(launcher, "time", types.SimpleNamespace(
        perf_counter=lambda: events.append("clock") or next(clock)))
    ds = SimpleNamespace(is_directed=False, name="fixture", adj=torch.zeros((2, 2)))
    rows = launcher.dynamic_launch(ds, "1", "leidenalg", mode="naive", use_gpu=True,
                                   verbose=0, record_timing=True)
    assert events == ["sync", "clock", "detector", "store", "sync", "clock", "score"]
    assert rows[0]["time"] == .75 and rows[0]["conversion_s"] == .25
    assert rows[0]["processing_s"] == 1.


@pytest.mark.parametrize("node", [[], ["--node", "cn36"]])
def test_submit_without_host_python_and_run_spooled_script(tmp_path, monkeypatch, node):
    import os
    import shutil

    root = tmp_path / "comnetx-s2cag"
    (root / "scripts/paper").mkdir(parents=True)
    script = root / "scripts/paper/run_revision.sh"
    shutil.copy2(ROOT / "scripts/paper/run_revision.sh", script)
    image = tmp_path / "enroot/comnetx_latest.sqsh"
    image.parent.mkdir()
    image.touch()
    spool = tmp_path / "spool"
    spool.mkdir()
    tools = tmp_path / "tools"
    tools.mkdir()
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("PYTHON_BIN", "/invalid/login-node-python")
    monkeypatch.delenv("COMNETX_IMAGE", raising=False)
    monkeypatch.setenv("SPOOL", str(spool))

    def tool(name, text):
        file = tools / name
        file.write_text("#!/bin/bash\nset -eu\n" + text)
        file.chmod(0o755)

    tool("git", "echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    tool("sbatch", """
        test -z "${CUDA_VISIBLE_DEVICES+x}"
        printf '%s\\n' "$@" >"$SPOOL/sbatch.args"
        while [[ $1 == --* ]]; do shift; done
        cp "$1" "$SPOOL/slurm_script"
        shift
        cd "$SPOOL"
        SLURM_JOB_ID=123 CUDA_VISIBLE_DEVICES=6 bash slurm_script "$@" >job.log
        echo '123;cluster'
    """)
    tool("srun", """
        printf '%s\\n' "$@" >"$SPOOL/srun.args"
        while [[ $1 == --* ]]; do shift; done
        exec "$@"
    """)
    # Replace only the container command in the fixture with a recorder.
    tool("bash", """
        if [[ $1 == scripts/paper/run_revision.sh ]]; then
            printf '%s\\n' "$PWD" "$COMNETX_EXPECTED_COMMIT" "$CUDA_VISIBLE_DEVICES" "$@" >"$SPOOL/run"
            exit 0
        fi
        exec /bin/bash "$@"
    """)
    forwarded = ["--paths-config", "datasets-info/paths/msu270.json",
                 "--output-dir", "output/revision-server-coo"]
    result = subprocess.run(["/bin/bash", script, "--slurm", *node, *forwarded],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "revision-123.log" in result.stdout
    submission = (spool / "sbatch.args").read_text().splitlines()
    assert "--gpus=1" in submission and "--nodes=1" in submission
    assert [s for s in submission if s.startswith("--nodelist=")] == (
        ["--nodelist=cn36"] if node else [])
    args = (spool / "srun.args").read_text().splitlines()
    assert f"--container-image={image.resolve()}" in args
    assert f"--container-mounts={root.resolve()}:{root.resolve()}" in args
    assert f"--container-workdir={root.resolve()}" in args
    assert (spool / "run").read_text().splitlines() == [
        str(root.resolve()), "a"*40, "6", "scripts/paper/run_revision.sh", *forwarded]


def test_detached_revision_without_git_in_container(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("COMNETX_EXPECTED_COMMIT", "a"*40)
    head = tmp_path / ".git/HEAD"
    head.parent.mkdir()
    head.write_text("a"*40 + "\n")
    assert server.checkout_commit() == "a"*40
    head.write_text("b"*40 + "\n")
    with pytest.raises(ValueError, match="changed after submission"):
        server.checkout_commit()
