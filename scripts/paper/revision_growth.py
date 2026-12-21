#!/usr/bin/env python3
"""Run one Leiden growth experiment or summarize a directory of completed jobs."""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
# Vertex count, stored records before symmetrization, reference classes.
GRAPHS = {
    "dyn_cora": (2708, 10556, 7),
    "dyn_acm": (3025, 26256, 3),
    "dyn_citeseer": (3327, 9104, 6),
    "patent": (12214, 41916, 6),
    "dyn_pubmed": (19717, 44338, 3),
    "arxivmath": (270013, 799745, 31),
}
VARIANTS = {"full": (None, None)}
VARIANTS.update({f"L{depth}-r{r}": (depth, r) for depth in range(1, 5) for r in range(3)})
PLAN = {
    f"{graph}-{q}-{name}": (graph, q, depth, radius)
    for q in (10, 100) for graph in GRAPHS
    for name, (depth, radius) in VARIANTS.items()
}


def jobs():
    return list(PLAN)


def input_files(job_id, paths_config):
    """Required files, using the same working-directory convention as Dataset."""
    graph, q, _, _ = PLAN[job_id]
    roots = json.loads(Path(paths_config).read_text())["dynamic"]
    if graph.startswith("dyn_"):
        folder = Path(roots["dyn_attr"]) / graph
        return [folder / f"{kind}_{graph[4:]}-{q}_batches.npz" for kind in ("dynamic", "feat")]
    folder = Path(roots["tgc"]) / graph
    return [folder / f"{graph}_coo_adj-{q}_batches.joblib", folder / f"{graph}_label.npy"]


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _settings(job_id):
    graph, q, depth, radius = PLAN[job_id]
    return dict(dataset=graph, protocol=f"0:{q}", loader_key=str(q), updates=q,
                method="full" if depth is None else "ComNetX", L=depth, r=radius,
                detector="leidenalg", seed=1, iterations=2, resolution=1.0,
                initial_partition="singletons", cpu_threads=1,
                quotient=None if depth is None else "coo_endpoint_sum",
                detector_init="previous full partition" if depth is None else "quotient singletons",
                timing="sum over all batches including batch 1, time_s excludes adapter conversion, "
                       "processing_s includes it, CUDA synchronized at timing boundaries")


def _measure(job_id, paths_config, device):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["COMNETX_PUBLIC_LEIDEN_ONLY"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import torch
    from datasets import Dataset
    from launcher import dynamic_launch
    import baselines.leiden  # Load the detector outside the first batch timer.

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. CPU runs require --device cpu.")
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    runtime = dict(host=platform.node(), device=device,
                   gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                   versions={name: version(name) for name in
                             ("torch", "numpy", "igraph", "leidenalg", "scikit-learn")})
    graph, q, depth, radius = PLAN[job_id]
    settings = _settings(job_id)
    files = input_files(job_id, paths_config)
    hashes = {str(path.resolve()): _digest(path) for path in files}
    ds = Dataset(graph, paths_config=paths_config)
    # A literal "0:q" selects a bootstrap file and skips the first observation.
    # The original growth loader and launcher both require the bare q.
    ds.load(batches_strategy=str(q))
    if ds.is_directed:
        ds._force_undirected()
    ds.features = None  # Topology only, class labels are used only for evaluation.
    n, count, classes = GRAPHS[graph]
    adj = ds.adj.coalesce()
    if (tuple(adj.shape) != (q, n, n) or adj.values().sum().item() != 2 * count
            or (adj.values() <= 0).any() or torch.unique(adj.indices()[0]).numel() != q):
        raise ValueError(f"{job_id}: unexpected graph dimensions, weights or batch count")
    if (ds.label is None or tuple(ds.label.shape) != (n,) or not torch.isfinite(ds.label).all()
            or torch.unique(ds.label).numel() != classes):
        raise ValueError(f"{job_id}: missing or inconsistent reference labels")

    records = dynamic_launch(
        ds, batches_strategy=str(q), underlying_static_method="leidenalg",
        mode="naive" if depth is None else "smart",
        smart_subcoms_depth=1 if depth is None else depth,
        smart_neighborhood_step=0 if radius is None else radius,
        verbose=0, use_gpu=(device == "cuda"), aggregation_mode="sum",
        resolution=1.0, cache_dir=None, ground_truth_metrics=True, record_timing=True,
        use_coo_quotient=settings["quotient"] == "coo_endpoint_sum",
    )
    return dict(job_id=job_id, settings=settings, runtime=runtime, inputs=hashes,
                records=records, summary=_metrics(records, q))


def _metrics(records, q):
    if len(records) != q:
        raise ValueError(f"Expected {q} timed batches, received {len(records)}")
    for row in records:
        if (not all(math.isfinite(v) for v in row.values()) or row["time"] <= 0
                or abs(row["modularity"]) > 1.00001 or row["conversion_s"] < 0
                or not math.isclose(row["processing_s"], row["time"] + row["conversion_s"])):
            raise ValueError(f"Invalid measurement: {row}")
    last = records[-1]
    if (abs(last["Final modularity"] - last["modularity"]) > 1e-5
            or not 0 <= last["NMI"] <= 1.00001):
        raise ValueError("Invalid final scores or mismatch with accumulated graph")
    return dict(Q=last["Final modularity"], NMI=last["NMI"],
                time_s=math.fsum(row["time"] for row in records),
                processing_s=math.fsum(row["processing_s"] for row in records),
                conversion_s=math.fsum(row["conversion_s"] for row in records))


def validate(record, job_id):
    if record["job_id"] != job_id or record["settings"] != _settings(job_id):
        raise ValueError(f"{job_id}: inconsistent job or settings")
    if record["runtime"]["device"] not in ("cpu", "cuda") or not record["runtime"]["versions"]:
        raise ValueError(f"{job_id}: incomplete runtime information")
    if len(record["inputs"]) != 2 or any(len(h) != 64 for h in record["inputs"].values()):
        raise ValueError(f"{job_id}: incomplete input checksums")
    if record["summary"] != _metrics(record["records"], PLAN[job_id][1]):
        raise ValueError(f"{job_id}: summary does not match raw measurements")


def _frontier(points, metric, timer="time_s"):
    """Maximize quality and minimize time; exact ties remain on the same front."""
    return {
        a["job_id"] for a in points
        if not any(b[metric] >= a[metric] and b[timer] <= a[timer]
                   and (b[metric] > a[metric] or b[timer] < a[timer]) for b in points)
    }


def summarize(folder):
    """Report partial runs, but assign Pareto membership only to complete 12-point grids."""
    folder = Path(folder)
    groups = {}
    environment = None
    fingerprints = {}
    for job_id, (graph, q, depth, radius) in PLAN.items():
        path = folder / f"{job_id}.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        validate(record, job_id)
        if environment is None:
            environment = record["runtime"]
        if (environment != record["runtime"] or
                fingerprints.setdefault((graph, q), record["inputs"]) != record["inputs"]):
            raise ValueError(f"{job_id}: incompatible runtime or inputs in growth study")
        groups.setdefault((graph, q), []).append(dict(
            job_id=job_id, dataset=graph, protocol=f"0:{q}", method=record["settings"]["method"],
            L=depth, r=radius, quotient=record["settings"]["quotient"], **record["summary"]))

    rows = []
    for group in groups.values():
        full = next((p for p in group if p["L"] is None), None)
        local = [p for p in group if p["L"] is not None]
        complete = len(local) == len(VARIANTS) - 1
        fronts = {m: _frontier(local, m) for m in ("Q", "NMI")} if complete else {}
        gross_front = _frontier(local, "Q", "processing_s") if complete else set()
        for p in group:
            if p is not full and full is not None:
                p.update(delta_Q=p["Q"] - full["Q"], delta_NMI=p["NMI"] - full["NMI"],
                         speedup_vs_full=full["time_s"] / p["time_s"],
                         speedup_with_conversion=full["processing_s"] / p["processing_s"])
            if p is not full and complete:
                p["pareto_Q_processing"] = int(p["job_id"] in gross_front)
                for metric, front in fronts.items():
                    p[f"pareto_{metric}_time"] = int(p["job_id"] in front)
            rows.append(p)

    columns = ("job_id", "dataset", "protocol", "method", "L", "r", "Q", "NMI", "time_s",
               "delta_Q", "delta_NMI", "speedup_vs_full", "pareto_Q_time", "pareto_NMI_time",
               "processing_s", "conversion_s", "speedup_with_conversion", "pareto_Q_processing",
               "quotient")
    for name, data in (("results", rows), ("pareto", [p for p in rows if p.get("pareto_Q_time")])):
        with (folder / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--paths-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.job not in PLAN:
        parser.error(f"Unknown job {args.job}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    record = _measure(args.job, args.paths_config, args.device)
    validate(record, args.job)
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "measurement.json"
        stage.write_text(text)
        stage.replace(args.output)
    print(args.job, record["summary"], flush=True)


if __name__ == "__main__":
    main()
