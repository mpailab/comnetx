"""Measure actual graph growth on the paired 730-day SNAP windows.

Use the old, fixed ID space only to prepare and check the same daily updates.
Both solvers receive only the vertices observed so far. The vertices arriving
on each UTC day are appended in increasing SNAP ID order. Existing isolates
stay in the graph. The saved ID vector maps every prefix back to SNAP IDs.
"""
from datetime import date, timedelta
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

if __package__:
    from . import revision_streams as streams
else:
    import revision_streams as streams


# SHA-256 of newline-joined id_order_sha256 and the 14 mixed edge_sha256
# values in each archived revision-server-coo/m5/streams/<period>.json.
SNAPSHOTS = {
    "sx-askubuntu-2014-02-21": "a65bbd8b6e352b0725a7e8edf6791c3b6c0890dcefbc15b5d9ebba4f599982c1",
    "sx-askubuntu-2016-03-06": "b8977c966adfebfc0e8384aab607f48b61fd6fa94651d69ab8da8398811c1510",
    "sx-mathoverflow-2014-02-21": "497b422410453a3f12ad5efff4defc94766a09d85ae99c448f2abc6edca1cf79",
    "sx-mathoverflow-2016-03-06": "ddc376190b9b8edae7128e0f56bf0c7aa3ad6972dacc11ac9e8a84615387e9ef",
}


def _grow(model, n):
    """Add isolates by changing the COO size, preserving all existing labels."""
    old = model.nodes_num
    if n < old:
        raise ValueError("Existing vertices must not be removed")
    if n == old:
        return
    a = model.adj
    # Input is a coalesced COO matrix. Adding empty rows and columns does
    # not change the coordinates or their lexicographic order.
    model.adj = torch.sparse_coo_tensor(a.indices(), a.values(), (n, n), is_coalesced=True)
    model.nodes_num = n
    model.size = model.adj.size()
    model.features = torch.cat((model.features, model.features.new_zeros((n - old, 1))))
    new_ids = torch.arange(old, n).expand(model.subcoms_depth, -1)
    model.coms = torch.cat((model.coms, new_ids), dim=1)


def _prepare(raw, end):
    """Prepare signed batches outside both timers and match the archived snapshots."""
    split = end - timedelta(days=streams.STEPS)
    start = split - timedelta(days=streams.WINDOW)
    first = streams.stamp(split)
    valid = raw[raw[:, 0] != raw[:, 1]]
    prior = np.unique(valid[valid[:, 2] < first, :2])
    prior_any = np.unique(raw[raw[:, 2] < first, :2])
    records = valid[(valid[:, 2] >= streams.stamp(start)) & (valid[:, 2] < streams.stamp(end))]
    ids, inv = np.unique(records[:, :2], return_inverse=True)
    u, v = np.sort(inv.reshape(-1, 2), axis=1).T
    size = len(ids)
    keys, ts = u * size + v, records[:, 2]
    current = np.unique(keys[ts < first])
    order = np.unique(np.r_[current // size, current % size])
    index = np.full(size, -1, dtype=np.int64)
    index[order] = np.arange(len(order))

    def translate(edges):
        a, b = index[edges // size], index[edges % size]
        assert np.all(a >= 0) and np.all(b >= 0)
        return np.sort(np.minimum(a, b) * len(order) + np.maximum(a, b))

    initial = translate(current)
    info = dict(start_utc=start.isoformat(), first_update_day_utc=split.isoformat(),
                end_exclusive_utc=end.isoformat(), universe=size, initial_active=len(order),
                initial_edges=len(initial), id_order_sha256=streams.array_hash(ids))
    batches = []
    for day in range(streams.STEPS):
        upper = first + (day + 1) * streams.DAY
        nxt = np.unique(keys[(ts >= upper - streams.WINDOW * streams.DAY) & (ts < upper)])
        add = np.setdiff1d(nxt, current, assume_unique=True)
        delete = np.setdiff1d(current, nxt, assume_unique=True)
        endpoints = np.unique(np.r_[add // size, add % size])
        new = endpoints[index[endpoints] == -1]
        index[new] = len(order) + np.arange(len(new))
        order = np.concatenate((order, new))
        batch = streams.sparse(len(order), translate(add), translate(delete))
        row = dict(day_utc=(split + timedelta(days=day)).isoformat(), n=len(order),
                   edges=len(nxt), inserted=len(add), deleted=len(delete), activated=len(new),
                   first_nonself=len(np.setdiff1d(ids[new], prior)),
                   first_ever=len(np.setdiff1d(ids[new], prior_any)),
                   edge_sha256=streams.array_hash(nxt), methods={})
        batches.append((batch, translate(nxt), row))
        current = nxt
    assert len(order) == size and np.array_equal(index[order], np.arange(size))
    hashes = [info["id_order_sha256"]] + [row["edge_sha256"] for _, _, row in batches]
    info["snapshot_digest_sha256"] = sha256("\n".join(hashes).encode()).hexdigest()
    return info, ids[order], initial, batches


def run(dataset: str, end: str, snap: Path, out: Path):
    name = f"{dataset}-{end}"
    if name not in SNAPSHOTS or streams.AlgorithmOptions is not None:
        raise ValueError("Expected one of the four SNAP periods and the public Leiden backend")
    if torch.get_num_threads() != 1 or not __debug__:
        raise RuntimeError("Use one CPU thread and enable validation")
    source = snap / f"{dataset}.txt.gz"
    if streams.digest(source) != streams.FILES[dataset]:
        raise ValueError(f"Unexpected SNAP checksum for {dataset}")
    info, ids, initial, batches = _prepare(np.loadtxt(source, dtype=np.int64), date.fromisoformat(end))
    if info["snapshot_digest_sha256"] != SNAPSHOTS[name]:
        raise ValueError(f"{name}: daily graphs differ from the original mixed stream")
    adj = streams.sparse(info["initial_active"], initial)
    seed, _ = streams.compute_initial_partition(adj, dataset, 0, subcoms_depth=streams.DEPTH)
    assert streams.Optimizer.hierarchy_is_nested(seed)
    variants = [("full", None, 1), ("r1", 1, streams.DEPTH)]
    models = {key: streams.Optimizer(adj, communities=seed[:depth].clone(), subcoms_depth=depth,
                                     use_coo_quotient=True) for key, _, depth in variants}
    arrays = dict(snap_ids=ids, initial=seed.numpy().astype(np.int32))
    steps = []
    for i, (delta, current, row) in enumerate(batches, 1):
        for key, radius, _ in variants:
            model = models[key]
            assert model.nodes_num + row["activated"] == row["n"]
            start = perf_counter_ns()
            _grow(model, row["n"])
            growth = perf_counter_ns() - start
            # As in the original measurements, copying labels for independent
            # verification and computing external quality scores are untimed.
            stats, _ = streams.update(model, delta, radius, current, model.coms.clone())
            stats.update(grow_ns=growth, update_ns=stats["elapsed_ns"],
                         elapsed_ns=growth + stats["elapsed_ns"],
                         hierarchy_sha256=streams.array_hash(model.coms.numpy()))
            arrays[f"mixed_{i}_{key}"] = model.coms.numpy().astype(np.int32)
            row["methods"][key] = stats
        variants.reverse()
        steps.append(row)
        print(f"{name} day {i}: {row['n']} vertices (+{row['activated']})", flush=True)
    base = out / name
    np.savez_compressed(base.with_suffix(".npz"), **arrays)
    info.update(dataset=dataset, input_sha256=streams.FILES[dataset], mode="mixed",
                window_days=streams.WINDOW, shifts=streams.STEPS, seed=1, iterations=2,
                resolution=1.0, r=1, L=streams.DEPTH, detector="leidenalg", cpu_threads=1,
                quotient="coo_endpoint_sum", id_order="append in ascending SNAP ID order by day",
                timing="elapsed_ns = grow_ns + update_ns, from prepared signed changes through stored labels",
                packages={p: version(p) for p in ("numpy", "torch", "igraph", "leidenalg")},
                initial_label_sha256=streams.array_hash(seed.numpy()),
                initial_q=streams.score(initial, seed[0].numpy()), trajectories={"mixed": steps},
                labels_npz_sha256=streams.digest(base.with_suffix(".npz")))
    streams.save_manifest(base.with_suffix(".json"), info)
    return info
