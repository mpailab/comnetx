"""Run the prespecified maintenance experiments, resume verified work and pack the results."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import maintenance_data as data
import maintenance_summary as tables
from revision_server import checkout_commit, environment, require, utc
from run_s2cag_pairs import ROOT, THREAD_VARS, FIXED_BACKEND, digest, json_hash, read_json, write_json

PAPER = Path("scripts/paper")
TEMPORAL = ("sx-mathoverflow", "sx-askubuntu")
ALL = data.DATASETS + (data.LONG, "youtube") + data.LARGE + TEMPORAL
PERIODS = ("2014-02-21", "2016-03-06")
GRID = [(l, r) for l in range(1, 5) for r in range(3)]
REF = (3, 1)


def panel(dataset, detector, features, seed):
    """One set of trajectories sharing inputs. Full controls are not duplicated."""
    name = f"{dataset}-{detector}-{features}-s{seed}"
    runs = []

    def add(init, kind, point=(None, None), interval=None):
        depth, radius = point
        tag = f"L{depth}-r{radius}" if depth else kind
        if interval:
            tag += f"-check{interval}"
        runs.append(dict(id=f"{name}-{init}-{tag}", dataset=dataset, detector=detector,
                         features=features, seed=seed, init=init, kind=kind, L=depth, r=radius,
                         interval=interval))

    add("standard", "full")
    if detector == "s2cag":
        for point in GRID if features == "random" else [(1, 1), REF]:
            add("standard", "local", point)
    elif dataset in data.DATASETS:
        for point in GRID:
            add("standard", "local", point)
            if point[0] > 1:  # Depth one is identical for these two initializations.
                add("multiscale", "local", point)
            add("recursive", "local", point)
        add("recursive", "full")
    elif dataset == data.LONG:
        add("standard", "local", (1, 1))
        add("standard", "local", REF)
        add("multiscale", "local", REF)
        for interval in (25, 100):
            add("standard", "periodic", (1, 1), interval)
    elif dataset == "youtube":
        for point in GRID:
            add("standard" if point[0] == 1 else "multiscale", "local", point)
        add("standard", "local", REF)
    else:
        for point in [(1, 1), REF]:
            add("standard", "local", point)
        add("multiscale", "local", REF)
        if dataset == "hyves":
            for r in (0, 2):
                add("standard", "local", (3, r))

    random.Random(name).shuffle(runs)
    if detector == "s2cag":
        # The requested k sequence is measured on the reference trajectory.
        add("standard", "matched_k")
    return dict(name=name, dataset=dataset, seed=seed, detector=detector,
                features=features, runs=runs)


def plan(graphs, seeds):
    groups = []
    for seed in seeds:
        for graph in data.DATASETS:
            if graph in graphs:
                groups.append(panel(graph, "leiden", "none", seed))
    for graph in (data.LONG,) + data.LARGE + ("youtube",):
        if graph in graphs:
            groups.append(panel(graph, "leiden", "none", 1))
    for graph in ("dyn_cora", "dyn_pubmed"):
        if graph in graphs:
            groups += [panel(graph, "s2cag", mode, 1) for mode in ("random", "dataset")]
    for graph in TEMPORAL:
        if graph in graphs:
            groups.extend(dict(name=f"{graph}-{date}", dataset=graph, end=date) for date in PERIODS)
    return groups


def update_count(dataset):
    if dataset == data.LONG:
        return 500
    return 8 if dataset == "dyn_citeseer" else 10


def count(groups):
    n = steps = 0
    for g in groups:
        if "end" in g:
            n += 2
            steps += 28
        else:
            n += len(g["runs"])
            steps += len(g["runs"]) * update_count(g["dataset"])
    return n, steps


def files_for(graph, args):
    if graph == "youtube" or graph in TEMPORAL:
        return [args.snap_dir / ("com-youtube.ungraph.txt.gz" if graph == "youtube" else graph+".txt.gz")]
    return data.input_files(graph, args.paths_config)


def unavailable(graphs, args):
    missing = {}
    for name in graphs:
        if name in data.DATASETS + data.LARGE + (data.LONG,):
            absent = data.missing_inputs(name, args.paths_config)
        else:
            absent = [str(p) for p in files_for(name, args) if not p.is_file()]
        if absent:
            missing[name] = absent
            print(f"MISSING {name}: {', '.join(absent)}", flush=True)
        elif name == "arxivlarge-sym" and len(files_for(name, args)) < 2:
            print("ArxivLarge labels unavailable. Only modularity will be evaluated.")
    print(f"Inputs present for {len(graphs)-len(missing)}/{len(graphs)} data streams.")
    return missing


def sources():
    paths = list(PAPER.glob("maintenance*.py"))
    for name in ("run_maintenance.sh", "revision_server.py", "revision_youtube.py",
                 "revision_streams.py", "revision_growth.py", "run_s2cag_pairs.py"):
        paths.append(PAPER / name)
    for folder in ("src", "baselines/S2CAG/src"):
        paths.extend(Path(folder).rglob("*.py"))
    paths.extend(Path("datasets-info/json").glob("*.json"))
    paths.append(Path("requirements/ieee-access-s2cag.txt"))
    return {str(f): digest(f) for f in sorted(paths)}


def identity(args, groups):
    # A new graph may become available between attempts. Its input hashes
    # are bound when that graph is first processed, not at campaign creation.
    return dict(schema=1, git_commit=checkout_commit(), sources=sources(),
                environment=environment(args.device), plan=groups, updates=dict(
                    optimizer="Algorithm 1", resolution=1, iterations=2, seed=1,
                    quotient="coo_endpoint_sum", order="fine-to-coarse", reported=0,
                    initial_seed="panel seed", bootstrap_device="cpu", full="own previous labels",
                    local="singleton quotient", random_features=dict(seed=42, width=64),
                    s2cag=FIXED_BACKEND, aggregation="mean",
                    time_s="neighborhood plus update, or full detector, minus conversion",
                    processing_s="time_s plus conversion, apply_s recorded separately",
                    periodic="also run full from previous labels, adopt on strict Q gain over local",
                    activation="CPU wall time including resize and batch application",
                    labels="int32 minima. Unpack masks little-endian to n bits and replace marked labels."))


def commit_result(target, fill):
    """A rename publishes a complete record and its state archive in one operation."""
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".stage-", dir=target.parent) as d:
        stage = Path(d) / "result"
        stage.mkdir()
        fill(stage)
        files = {p.name: digest(p) for p in sorted(stage.iterdir())}
        require(files, f"No output for {target}")
        write_json(stage / "done.json", dict(files=files, utc=utc(),
                   slurm_job=os.getenv("SLURM_JOB_ID"), host=os.uname().nodename))
        stage.rename(target)


def verify_dir(folder, expected):
    record = read_json(folder / "done.json")
    require(set(record["files"]) == set(expected), f"Unexpected result set at {folder}")
    for name, checksum in record["files"].items():
        require(digest(folder / name) == checksum, f"Changed file: {folder/name}")


def run_folder(out, spec):
    return out / "runs" / spec["id"]


def init_folder(out, group):
    return out / "initial" / f"{group['dataset']}-s{group['seed']}"


def activation_folder(out, group):
    return out / "activation" / group["name"]


def check_stream(base, name, stream):
    """Bind all seeds of a graph to exactly the same snapshots and annotations."""
    for path in sorted((base / "initial").glob(f"{name}-s*/inputs.json")):
        previous = read_json(path)["stream"]
        require(previous == stream, f"Input changed across seeds for {name}: {path}")


def worker(args, group):
    """One fresh process per panel. Read the input once, reset the model for each run."""
    import numpy as np
    import torch
    import maintenance_init
    import maintenance_run as run
    import run_s2cag_pairs as pairs

    base = args.output_dir
    name = group["dataset"]
    ident = read_json(base / "campaign.json")["config"]
    require(ident["git_commit"] == checkout_commit() and ident["sources"] == sources(),
            "Sources changed during the campaign")
    spectral = group.get("detector") == "s2cag"
    device = "cpu" if "end" in group else args.device
    pairs.runtime(dict(runtime=dict(device=device, cpu_threads=1, seed=1)), need_s2=spectral)
    if "end" in group:
        import maintenance_activation
        commit_result(activation_folder(base, group),
                      lambda folder: maintenance_activation.run(name, group["end"], args.snap_dir, folder))
        return

    batches, truth, meta = (run.youtube_stream(files_for(name, args)[0]) if name == "youtube"
                             else data.load_stream(name, args.paths_config))
    check_stream(base, name, meta)
    run.warm_up(spectral, device)
    init = init_folder(base, group)
    modes = ["standard", "multiscale"]
    if name in data.DATASETS:
        modes.append("recursive")

    def prepare(folder):
        matrices, info = maintenance_init.build(batches[0], group["seed"], modes)
        np.savez_compressed(folder / "hierarchies.npz", **{
            key: value.numpy().astype("<i4") for key, value in matrices.items()})
        write_json(folder / "inputs.json", dict(stream=meta, seed=group["seed"], initial=info))

    if not init.exists():
        commit_result(init, prepare)
    verify_dir(init, ("inputs.json", "hierarchies.npz"))
    saved = read_json(init / "inputs.json")
    require(saved["stream"] == meta and saved["seed"] == group["seed"], f"Changed input for {name}")
    with np.load(init / "hierarchies.npz", allow_pickle=False) as states:
        starts = {k: torch.from_numpy(states[k]).long() for k in modes}
    x = run.features_for(name, args.paths_config, group["features"], meta["n"])
    print("Initial community counts:", {k: v["sizes"] for k, v in saved["initial"].items()})
    reference = None
    for i, spec in enumerate(group["runs"], 1):
        folder = run_folder(base, spec)
        if not folder.exists():
            tic = time.monotonic()
            print(f"{utc()} {i}/{len(group['runs'])} {spec['id']}", flush=True)
            mode = spec["init"]
            cost = saved["initial"][mode]["prefix_s"][(spec["L"] or 1)-1]
            control = reference if spec["kind"] == "matched_k" else None
            if spec["kind"] == "matched_k":
                require(reference is not None, "Missing matched-k reference")
            commit_result(folder, lambda d: run.measure(
                spec, (batches, truth, meta), starts[mode], cost, x, device, d, control))
            print(f"  checkpoint saved in {time.monotonic()-tic:.2f} s", flush=True)
        if spectral and (spec["init"], spec["L"], spec["r"]) == ("standard", 3, 1):
            reference = read_json(folder / "run.json")


def collect(out, groups):
    runs, complete, folders = [], set(), set()
    streams = {}
    for g in groups:
        if "end" in g:
            folder = activation_folder(out, g)
            if folder.exists():
                verify_dir(folder, (g["name"]+".json", g["name"]+".npz"))
                info = read_json(folder / (g["name"]+".json"))
                require(len(info["trajectories"]["mixed"]) == 14, "Incomplete daily series")
                folders.add(folder)
                complete.add(g["name"])
            continue
        initial = init_folder(out, g)
        if initial.exists() and initial not in folders:
            verify_dir(initial, ("inputs.json", "hierarchies.npz"))
            meta = read_json(initial / "inputs.json")["stream"]
            require(streams.setdefault(g["dataset"], meta) == meta, f"Inconsistent data in {initial}")
            folders.add(initial)
        found = 0
        for spec in g["runs"]:
            folder = run_folder(out, spec)
            if folder.exists():
                require(initial in folders, f"Missing initial state for {spec['id']}")
                verify_dir(folder, ("run.json", "changes.npz"))
                result = read_json(folder / "run.json")
                require(all(result.get(k)==v for k, v in spec.items()), f"Wrong settings in {folder}")
                stream = streams[g["dataset"]]
                require(result["stream_sha256"] == json_hash(stream["batch_sha256"])
                        and result["label_sha256"] == stream["label_sha256"]
                        and [row["batch_sha256"] for row in result["rows"]] == stream["batch_sha256"][1:],
                        f"Wrong snapshots in {folder}")
                require(len(result["rows"]) == update_count(g["dataset"]),
                        f"Incomplete stream: {spec['id']}")
                tables._validate(result)
                runs.append(result)
                folders.add(folder)
                found += 1
        if found == len(g["runs"]):
            complete.add(g["name"])
    return runs, complete, folders


def pack(out, state, runs, folders):
    tables.summarize(out, runs)
    names = {"campaign.json", "results.csv", "steps.csv", "pareto.csv"}
    for folder in folders:
        names.add(str((folder / "done.json").relative_to(out)))
        for item in read_json(folder / "done.json")["files"]:
            names.add(str((folder / item).relative_to(out)))
    (out / "SHA256SUMS").write_text("".join(f"{digest(out / p)}  {p}\n" for p in sorted(names)))
    suffix = ".zip" if state["status"] == "complete" else "-partial.zip"
    archive = out.with_name(out.name + suffix)
    temp = archive.with_suffix(".zip.tmp")
    with ZipFile(temp, "w", allowZip64=True) as z:
        for p in sorted(names | {"SHA256SUMS"}):
            z.write(out / p, p, compress_type=ZIP_STORED if p.endswith(".npz") else ZIP_DEFLATED)
    with ZipFile(temp) as z:
        require(z.testzip() is None, f"CRC failure {temp}")
    temp.replace(archive)
    days = sum(p.parent.name == "activation" for p in folders) * 14
    print(f"{state['status'].upper()} {len(runs) + 2 * (days // 14)} trajectories, "
          f"{sum(len(r['rows']) for r in runs) + 2 * days} measured updates. "
          f"Archive: {archive}\nSHA256 {digest(archive)}")


def campaign(args, groups, missing, lock):
    out = args.output_dir
    config = identity(args, groups)
    manifest = out / "campaign.json"
    if manifest.exists():
        state = read_json(manifest)
        changes = [k for k,v in config.items() if v != state["config"].get(k)]
        require(not changes, f"Campaign changed {changes}. Resume on the same host and commit or select another directory.")
    else:
        require(not any(out.iterdir()) and not any(out.with_name(out.name+s).exists()
                for s in (".zip","-partial.zip")), f"Existing output in {out}. Choose a new directory.")
        state = dict(config=config, started=utc(), attempts=[])
        write_json(manifest, state)
    _, complete, _ = collect(out, groups)
    attempt = dict(utc=utc(), slurm_job=os.getenv("SLURM_JOB_ID"), missing=missing,
                   paths_sha256=digest(args.paths_config) if args.paths_config.exists() else None,
                   outcomes={})
    state["attempts"].append(attempt)
    state["status"] = "running"
    write_json(manifest, state)
    for i, g in enumerate(groups, 1):
        name = g["name"]
        if name in complete or g["dataset"] in missing:
            continue
        print(f"{utc()} [{i}/{len(groups)}] {name}", flush=True)
        start = time.monotonic()
        env = dict(os.environ, PYTHONHASHSEED="1", COMNETX_PUBLIC_LEIDEN_ONLY="1",
                   PYTHONOPTIMIZE="0", **dict.fromkeys(THREAD_VARS, "1"))
        if "end" in g or args.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        code = subprocess.call([sys.executable, "-u", __file__, *sys.argv[1:], "--worker", name],
                               env=env, pass_fds=(lock,))
        attempt["outcomes"][name] = dict(exit_code=code, elapsed_s=time.monotonic()-start)
        write_json(manifest, state)
        if code:
            print(f"FAILED {name} (code {code}). Continuing independent panels.", flush=True)
    runs, complete, folders = collect(out, groups)
    state["pending"] = [g["name"] for g in groups if g["name"] not in complete]
    state["planned_trajectories"], state["planned_updates"] = count(groups)
    state["status"] = "partial" if state["pending"] else "complete"
    state["finished"] = utc()
    write_json(manifest, state)
    pack(out, state, runs, folders)
    if state["pending"]:
        print("INCOMPLETE. Pending:", ", ".join(state["pending"]), flush=True)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=data.DEFAULT_CONFIG)
    parser.add_argument("--snap-dir", type=Path, default=Path("output/revision-inputs/snap"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/maintenance-server"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--graphs", choices=ALL, nargs="+", default=list(ALL))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1,2,3,4,5],
                        help="Initial Leiden seeds for the six source graphs. Other panels use seed 1.")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 1 or max(args.seeds) > 5
            or len(set(args.graphs)) != len(args.graphs)):
        parser.error("Select distinct graphs and distinct initial seeds from 1 to 5")
    os.chdir(ROOT)
    groups = plan(args.graphs, args.seeds)
    if args.plan:
        for g in groups:
            print(g["name"], *count([g]))
        print("Total trajectories and measured updates:", *count(groups))
        return 0
    if args.worker:
        sys.path.insert(0, str(ROOT / "src"))
        worker(args, next(g for g in groups if g["name"] == args.worker))
        return 0
    missing = unavailable(args.graphs, args)
    if args.check_inputs:
        return 2 if len(missing)==len(args.graphs) else 0
    if len(missing)==len(args.graphs):
        parser.error("No usable inputs. Check --paths-config and --snap-dir")
    out = args.output_dir.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not args.output_dir.is_symlink() and out != ROOT, "Select a separate result directory")
    out.mkdir(exist_ok=True)
    with out.with_name("." + out.name + ".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return campaign(args, groups, missing, guard.fileno())


if __name__ == "__main__":
    sys.exit(main())
