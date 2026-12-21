"""Run the growth grid and CPU replays sequentially, resuming verified work."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

import revision_growth as growth
from run_s2cag_pairs import ROOT, THREAD_VARS, digest, read_json, write_json

PAPER = Path("scripts/paper")
INPUTS = Path("output/revision-inputs")
PREVIOUS_PATHS = "e11fe6035946fc6e800893195b5b8100917ceb1190203dd9ff4c27ceb14a5350"
SNAP = {
    "sx-askubuntu.txt.gz": ("sx-askubuntu.txt.gz",
        "54af4be03bf77030e8894e445679c4e20614f0b82d68fc8cb49431f70e07a0f6"),
    "sx-mathoverflow.txt.gz": ("sx-mathoverflow.txt.gz",
        "cdc635fda76dab06ab02ca242563fa333bb83d096571342ef0326d85ff0c04da"),
    "com-youtube.ungraph.txt.gz": ("bigdata/communities/com-youtube.ungraph.txt.gz",
        "dff1b97ba7d2fa9c59884b67dcd2275e717ff9501f86ed82ce6582ed4971f3e0"),
}
CPU_JOBS = ("example", "profile", "attributes", "streams", "atoms", "verify", "youtube")
PROFILE_GRAPHS = ("dyn_cora", "dyn_pubmed", "arxivmath")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def plan(only):
    jobs = []
    if only != "m5":
        # Interleave depths and radii within each graph/protocol. A fixed order
        # across retries keeps the campaign independent of the observed scores.
        rng = random.Random(42)
        for q in (10, 100):
            for graph in growth.GRAPHS:
                block = [j for j in growth.jobs() if growth.PLAN[j][:2] == (graph, q)]
                rng.shuffle(block)
                jobs.extend(block)
    if only != "growth":
        jobs.extend(CPU_JOBS)
    return jobs


def input_files(paths, only):
    roots = read_json(paths)["dynamic"]
    files = set()
    if only != "m5":
        for job in growth.jobs():
            files.update(growth.input_files(job, paths))
    if only != "growth":
        for name, q in (("cora", 1), ("cora", 1000), ("pubmed", 1000)):
            for kind in ("dynamic", "feat"):
                files.add(Path(roots["dyn_attr"]) / f"dyn_{name}" / f"{kind}_{name}-{q}_batches.npz")
        base = Path(roots["tgc"]) / "arxivmath"
        files.update([base / "arxivmath_coo_adj-1000_batches.joblib", base / "arxivmath_label.npy"])
    for name in ("arxivmath", "patent"):
        f = Path(roots["tgc"]) / name / f"{name}_feat.npy"
        if f.is_file() and (only != "m5" or name == "arxivmath"):
            files.add(f)
    return sorted(files)


def resolve_paths(explicit, only):
    directory = Path("datasets-info/paths")
    if explicit:
        candidates = [explicit]
    else:
        known = sorted(directory.glob("*.json"))
        previous = [f for f in known if digest(f) == PREVIOUS_PATHS]
        candidates = [INPUTS / "paths.json", *previous, directory / "cn69.json", directory / "astra.json"]
    problems = []
    for paths in dict.fromkeys(candidates):
        if not paths.is_file():
            problems.append(f"Missing config {paths}")
            continue
        files = input_files(paths, only)
        missing = [str(f) for f in files if not f.is_file()]
        if not missing:
            return paths.resolve(), files
        problems.append(f"{paths}: {len(missing)} missing, including {', '.join(missing[:3])}")
    raise FileNotFoundError("\n".join(problems) + "\nPass --paths-config with the prepared dataset roots.")


def prepare_snap(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in SNAP.items():
        target = folder / name
        if not target.exists():
            url = "https://snap.stanford.edu/data/" + remote
            for attempt in range(3):
                try:
                    print("Downloading", url)
                    with TemporaryDirectory(dir=folder) as tmp:
                        part = Path(tmp) / name
                        with urlopen(url, timeout=90) as src, part.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        require(digest(part) == expected, f"Unexpected SNAP checksum for {name}")
                        part.replace(target)
                    break
                except OSError as exc:
                    if attempt == 2:
                        raise RuntimeError(f"Copy the original {name} to {folder} and resume") from exc
                    time.sleep(3 * (attempt + 1))
        require(digest(target) == expected, f"Wrong input {target}. Original file left untouched.")


def sources():
    files = [PAPER / x for x in ("run_revision.sh", "run_s2cag_pairs.py", "profile_smart_workload.py")]
    files += [PAPER / f"revision_{name}.py" for name in
              ("growth", "server", "example", "attributes", "streams", "streams_atoms",
               "streams_verify", "youtube")]
    for base in (Path("src"), Path("baselines/S2CAG/src")):
        files.extend(base.rglob("*.py"))
    files += list(Path("datasets-info/json").glob("*.json"))
    files.append(Path("requirements/ieee-access-s2cag.txt"))
    return {str(f): digest(f) for f in sorted(files)}


def environment(device):
    info = Path("/proc/cpuinfo")
    cpu = platform.processor() or platform.machine()
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    packages = {}
    for line in Path("requirements/ieee-access-s2cag.txt").read_text().splitlines():
        if "==" in line:
            name, expected = line.split("==")
            packages[name] = version(name)
            require(packages[name].split("+")[0] == expected, f"Expected {line}, found {packages[name]}")
    env = dict(host=platform.node(), cpu=cpu, platform=platform.platform(), python=platform.python_version(),
               packages=packages, device=device, public_leiden=True, cpu_threads=1)
    if device == "cuda":
        import torch
        require(torch.cuda.is_available(), "No CUDA device. Check GPU allocation and CUDA_VISIBLE_DEVICES.")
        props = torch.cuda.get_device_properties(0)
        env.update(gpu=props.name, gpu_memory_bytes=props.total_memory, cuda=torch.version.cuda)
    return env


def hashes(files):
    return {str(f.resolve()): digest(f) for f in files}


def checkout_commit():
    # A detached checkout can be verified even if Git is absent from the image.
    head = ROOT / ".git" / "HEAD"
    commit = head.read_text().strip() if head.is_file() else ""
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        commit = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
    require(commit, "Cannot determine Git revision. Run from a repository checkout.")
    expected = os.environ.get("COMNETX_EXPECTED_COMMIT")
    require(not expected or expected == commit, "Checkout changed after submission. Resubmit the job.")
    return commit


def identity(args):
    paths, files = resolve_paths(args.paths_config, args.only)
    args.paths_config = paths
    print("Dataset paths:", paths)
    # No server solver is run in the coordinator.
    device = "cpu" if args.only == "m5" else args.device
    commit = checkout_commit()
    return dict(schema=1, git_commit=commit, only=args.only, jobs=plan(args.only),
                environment=environment(device), sources=sources(), paths_sha256=digest(paths),
                inputs=hashes(files), snap={} if args.only == "growth" else
                {name: sha for name, (_, sha) in SNAP.items()})


def open_campaign(out, config):
    path = out / "campaign.json"
    if path.exists():
        state = read_json(path)
        changed = [k for k, v in config.items() if state["config"].get(k) != v]
        if "environment" in changed:
            before, after = state["config"]["environment"], config["environment"]
            keys = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            if before.get("host") != after.get("host"):
                raise ValueError(f"Campaign started on {before['host']}, now on {after['host']}. "
                                 f"Resubmit with --slurm --node {before['host'].split('.')[0]}.")
            changed[changed.index("environment")] = "environment: " + ", ".join(keys)
        require(not changed, f"Campaign changed ({', '.join(changed)}). Use a fresh --output-dir.")
        require(list(state["completed"]) == config["jobs"][:len(state["completed"])],
                "Unexpected order of completed jobs")
        for job, record in state["completed"].items():
            require(job in config["jobs"] and record["files"], f"Unexpected checkpoint {job}")
            for name, expected in record["files"].items():
                require((out / name).is_file() and digest(out / name) == expected,
                        f"Changed or missing result {name}. Preserve it and use a new --output-dir.")
        return state
    require(not any(out.iterdir()) and not out.with_name(out.name + ".zip").exists(),
            f"Refusing to replace existing files in {out} or its ZIP. Use a fresh --output-dir.")
    state = dict(config=config, started_utc=utc(), completed={}, status="running")
    write_json(path, state)
    return state


def command(job, args, work, cpu):
    """Return command arguments, temporary result and final result."""
    out, paths, snap = args.output_dir, args.paths_config, args.snap_dir
    m5 = out / "m5"
    streams = m5 / "streams"
    atoms = m5 / "atoms.json"
    if job in growth.PLAN:
        name = job + ".json"
        return (["revision_growth.py", "--job", job, "--paths-config", paths,
                 "--device", args.device, "--output", work / name], work / name, out / "growth" / name)
    if job == "streams":
        return (["revision_streams.py", "--data", snap, "--out", streams,
                 "--cpu", cpu, "--resume"], streams, streams)
    if job == "verify":
        return (["revision_streams_verify.py", "--data", snap, "--results", streams,
                 "--atoms", atoms, "--write-csv"], streams / "summary.csv", streams / "summary.csv")
    name = {"example": "example.json", "atoms": "atoms.json"}.get(job, job)
    dest = work / name
    commands = {
        "example": ["revision_example.py", "--output", dest],
        "attributes": ["revision_attributes.py", dest, "--paths-config", paths],
        "youtube": ["revision_youtube.py", snap / "com-youtube.ungraph.txt.gz", dest],
        "atoms": ["revision_streams_atoms.py", "--data", snap, "--results", streams, "--output", dest],
        "profile": ["profile_smart_workload.py", "--datasets", *PROFILE_GRAPHS,
                    "--batches", "999:10", "--methods", "leidenalg", "--paths-config", paths,
                    "--cache-dir", dest / "initial-hierarchies", "--output-dir", dest,
                    "--name", "scope-sizes", "--smart-depth", "3", "--smart-radius", "1",
                    "--aggregation-mode", "sum", "--variants", "full", "--max-updates", "10",
                    "--force-undirected", "--ground-truth-metrics"],
    }
    return commands[job], dest, m5 / name


def validate(job, path, config):
    if job in growth.PLAN:
        row = read_json(path)
        growth.validate(row, job)
        require(row["runtime"]["device"] == config["environment"]["device"] and
                row["runtime"]["host"] == config["environment"]["host"] and
                row["runtime"]["gpu"] == config["environment"].get("gpu") and
                all(config["inputs"].get(k) == v for k, v in row["inputs"].items()),
                f"{job}: unexpected device, host or input")
    elif job == "profile":
        data = read_json(path / "scope-sizes.json")
        require(data["status"] == "completed" and not data["errors"] and
                [x["base_dataset"] for x in data["profiles"]] == list(PROFILE_GRAPHS) and
                all(x["device"] == "cpu" and not x["incomplete"] and len(x["rows"]) == 10
                    for x in data["profiles"]), "Incomplete structural measurements")
    elif job == "attributes":
        data = read_json(path / "quality.json")
        require(digest(path / "partitions.npz") == data["partitions_sha256"] and
                len(data["rows"]) == 4 and all(len(rows) == 5 for rows in data["rows"].values()),
                "Incomplete feature replay")
        if data["input_hash_mismatches"]:
            print("WARNING: Cora tensor hashes differ from the Mac inputs:", data["input_hash_mismatches"])
    elif job == "youtube":
        draws = read_json(path / "quality.json")["draws"]
        require([d["seed"] for d in draws] == [1, 2, 3] and
                all(len(set(d["deleted_edge_indices"])) == 299 and
                    set(d["methods"]) == {"full", "0", "1", "2"} for d in draws),
                "Incomplete YouTube deletion runs")
    elif job == "example":
        require(len(read_json(path)["detector_labels"]) == 2, "Incomplete worked example")
    elif job == "streams":
        manifest = read_json(path / "manifest.json")
        require(len(manifest["output_sha256"]) == 8 and
                all(digest(path / k) == v for k, v in manifest["output_sha256"].items()),
                "Incomplete or modified temporal measurements")
    elif job == "atoms":
        require(read_json(path)["summary"]["steps"] == 56, "Incomplete replay of residual atoms")
    elif job == "verify":
        require(len(path.read_text().splitlines()) == 17, "Expected 16 daily comparisons")


def execute(job, args, state, lock, recovering=False):
    out = args.output_dir
    log = out / "logs" / (job + ".log")
    log.parent.mkdir(exist_ok=True)
    config = state["config"]
    start = time.monotonic()
    with TemporaryDirectory(dir=out, prefix=".work-") as stage:
        cmd, result, final = command(job, args, Path(stage), config["environment"]["cpu"])
        # Only streams use a durable work directory. Their own manifest commits
        # one period at a time. All other measurements are published atomically.
        if job == "verify" and result.exists() and recovering:
            # A partial CSV can always be rebuilt from the verified traces.
            result.replace(Path(stage) / "previous-summary.csv")
        if result == final or not final.exists():
            env = dict(os.environ, COMNETX_PUBLIC_LEIDEN_ONLY="1", PYTHONHASHSEED="1",
                       PYTHONOPTIMIZE="0", **dict.fromkeys(THREAD_VARS, "1"))
            if job not in growth.PLAN or args.device == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            with log.open("a") as f:
                print(utc(), job, file=f, flush=True)
                process = subprocess.run([sys.executable, "-u", PAPER / cmd[0], *cmd[1:]],
                                         env=env, stdout=f, stderr=subprocess.STDOUT,
                                         pass_fds=(lock,))
            if process.returncode != 0:
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-10:])
                raise RuntimeError(f"{job} failed. See {log}\n{tail}")
            validate(job, result, config)
            if result != final:
                final.parent.mkdir(parents=True, exist_ok=True)
                result.replace(final)
        else:
            # Interrupted after a validated atomic rename but before the journal update.
            require(recovering and log.exists(), f"Untracked output {final}")
            validate(job, final, config)
        files = [final] if final.is_file() else sorted(f for f in final.rglob("*") if f.is_file())
        return dict(finished_utc=utc(), wall_seconds=round(time.monotonic() - start, 3),
                    files={str(f.relative_to(out)): digest(f) for f in files})


def pack(out, state):
    archive = out.with_name(out.name + ".zip")
    names = {"campaign.json"}
    for job, result in state["completed"].items():
        for name, sha in result["files"].items():
            require(digest(out / name) == sha, f"Output changed: {name}")
            names.add(name)
        names.add(f"logs/{job}.log")
    if state["config"]["only"] != "m5":
        names.update(["growth/results.csv", "growth/pareto.csv"])
    checks = "".join(f"{digest(out / f)}  {f}\n" for f in sorted(names))
    (out / "SHA256SUMS").write_text(checks)
    tmp = archive.with_name(archive.name + ".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name in sorted(names | {"SHA256SUMS"}):
            z.write(out / name, name)
    with ZipFile(tmp) as z:
        require(z.testzip() is None, f"Archive failed CRC verification: {tmp}")
    tmp.replace(archive)
    print(f"COMPLETE {len(state['completed'])} jobs. Archive: {archive}\nSHA256 {digest(archive)}")


def run(args, lock):
    out = args.output_dir
    config = identity(args)
    path = out / "campaign.json"
    resuming = path.exists()
    if config["snap"] and not resuming:
        prepare_snap(args.snap_dir)
    state = open_campaign(out, config)
    jobs = config["jobs"]
    print(f"{utc()} {len(state['completed'])}/{len(jobs)} completed. Output: {out}")
    if config["snap"] and resuming and not all(k in state["completed"] for k in CPU_JOBS):
        prepare_snap(args.snap_dir)
    if state.get("status") == "complete":
        print("Verified completed campaign. No measurements will be repeated.")
    else:
        # Slurm may renumber a GPU on resubmission. Keep this identifier
        # with the allocation, while checking host, GPU model and memory.
        state.setdefault("allocations", []).append(dict(
            started_utc=utc(), completed_before=len(state["completed"]),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
        ))
    for index, job in enumerate(jobs, start=1):
        if job in state["completed"]:
            continue
        print(f"{utc()} [{index}/{len(jobs)}] {job}", flush=True)
        recovering = state.get("active") == job
        state.update(status="running", active=job)
        write_json(path, state)
        state["completed"][job] = execute(job, args, state, lock, recovering)
        state.pop("active")
        write_json(path, state)
        print("  done in", state["completed"][job]["wall_seconds"], "s")
        if job in growth.PLAN and index % len(growth.VARIANTS) == 0:
            rows = growth.summarize(out / "growth")
            require(len(rows) == index, "Unexpected number of growth records")
    require(set(state["completed"]) == set(jobs), "Incomplete job list")
    if args.only != "m5":
        rows = growth.summarize(out / "growth")
        require(len(rows) == len(growth.jobs()) and
                all("pareto_Q_time" in p and "speedup_vs_full" in p for p in rows if p["L"]),
                "Incomplete growth study")
    require(sources() == config["sources"] and digest(args.paths_config) == config["paths_sha256"]
            and hashes(input_files(args.paths_config, args.only)) == config["inputs"],
            "Inputs or source files changed during the campaign")
    state.update(status="complete")
    state.setdefault("finished_utc", utc())
    write_json(path, state)
    pack(out, state)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(prog="bash scripts/paper/run_revision.sh", description=__doc__)
    parser.add_argument("--only", choices=("all", "growth", "m5"), default="all",
                        help="Default: 156 growth runs, then CPU replays")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Growth tensors only. The Mac replays always use CPU.")
    parser.add_argument("--paths-config", type=Path, help="Dataset roots (default: detect previous config or cn69)")
    parser.add_argument("--snap-dir", type=Path, default=INPUTS / "snap",
                        help="Directory for the three SNAP files. Missing files are downloaded.")
    parser.add_argument("--output-dir", type=Path, help="New or resumable campaign directory under output/")
    args = parser.parse_args()
    suffix = "" if args.only == "all" else "-" + args.only
    args.output_dir = (args.output_dir or Path("output/revision-server" + suffix)).resolve()
    args.snap_dir = args.snap_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir.with_name("." + args.output_dir.name + ".lock")
    lock = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A process is already running in this output directory.")
        run(args, lock)
    finally:
        os.close(lock)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        raise SystemExit(f"Stopped: {error}")
