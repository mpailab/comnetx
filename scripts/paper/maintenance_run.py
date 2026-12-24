"""Paired maintenance trajectories. Charge only scores required for a decision."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score

from baselines.leiden import leidenalg_partition
from optimizer import Optimizer
from maintenance_data import _hash, input_files
from run_s2cag_pairs import digest, json_hash, tensor_hash, write_json


def youtube_stream(path):
    """Ten successive disjoint deletion batches on the public undirected graph."""
    from revision_youtube import adj, SHA

    if digest(path) != SHA:
        raise ValueError(f"Unexpected YouTube archive: {path}")
    raw = np.loadtxt(path, dtype=np.int64)
    n, m = 1134890, 2987624
    ids, inverse = np.unique(raw, return_inverse=True)
    edges = inverse.reshape(raw.shape)
    if len(ids) != n or edges.shape != (m, 2) or np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("Unexpected YouTube input")
    initial = adj(edges, n, 1)
    if initial._nnz() != 2*m:
        raise ValueError("Duplicate edges in YouTube input")
    deleted = np.random.default_rng(42).choice(m, size=(10, 299), replace=False)
    batches = [initial] + [adj(edges[indices], n, -1) for indices in deleted]
    return batches, None, dict(dataset="youtube", n=n, inputs={str(path.resolve()): SHA},
                               protocol="10x299-deletions", updates=10, sampling_seed=42,
                               deleted_edge_indices=deleted.tolist(), label_sha256=None,
                               batch_sha256=[_hash(a) for a in batches])


def features_for(name, config, mode, n):
    if mode == "none":
        return None
    if mode == "random":
        return torch.randn((n, 64), generator=torch.Generator(device="cpu").manual_seed(42))
    with np.load(input_files(name, config)[1], allow_pickle=False) as f:
        x = torch.from_numpy(f["features"]).float()
    if x.ndim != 2 or len(x) != n or not torch.isfinite(x).all():
        raise ValueError(f"{name}: invalid feature matrix")
    return x


def nmi(truth, labels):
    if truth is None:
        return None
    return float(normalized_mutual_info_score(truth.numpy(), labels.cpu().numpy(),
                                               average_method="arithmetic"))


def modularity(adj, y):
    """Directed weighted formula at gamma=1, including loops. Use float64 throughout."""
    from metrics import Metrics
    return float(Metrics.modularity(adj.double(), y))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def check_hierarchy(h):
    ids = torch.arange(h.size(1), device=h.device)
    if ((h < 0).any() or (h > ids).any() or not torch.equal(h.gather(1, h), h)
            or not Optimizer.hierarchy_is_nested(h)):
        raise ValueError("Noncanonical or nonnested labels")
    return (h == ids).sum(1).tolist()


def bitpack(mask):
    return np.packbits(mask.cpu().numpy(), bitorder="little")


def store_transition(arrays, step, before, after, endpoints, expanded):
    """A mask and the new representatives suffice to reconstruct each row exactly."""
    key = f"t{step}"
    arrays[key + "_endpoints"] = bitpack(endpoints)
    if expanded is not None:
        arrays[key + "_B"] = bitpack(expanded)
    for level, (old, new) in enumerate(zip(before, after)):
        changed = new != old
        arrays[f"{key}_L{level}_mask"] = bitpack(changed)
        arrays[f"{key}_L{level}_labels"] = new[changed].cpu().numpy().astype("<i4")


def verify_transitions(path, start, rows):
    """Replay the exported deltas and compare with every in-memory partition."""
    state = start.clone().cpu()
    n = state.shape[1]
    with np.load(path, allow_pickle=False) as saved:
        def mask(key):
            bits = np.unpackbits(saved[key], bitorder="little")
            if len(bits) != 8 * ((n + 7) // 8) or bits[n:].any():
                raise ValueError(f"Invalid mask: {key}")
            return bits[:n].astype(bool)

        for row in rows:
            key = f"t{row['step']}"
            endpoints = mask(key + "_endpoints")
            if endpoints.sum() != row["endpoints"]:
                raise ValueError(f"Incorrect endpoint count: {key}")
            if "B" in row:
                expanded = mask(key + "_B")
                if expanded.sum() != row["B"] or (endpoints & ~expanded).any():
                    raise ValueError(f"Incorrect expanded neighborhood: {key}")
            for level, labels in enumerate(state.numpy()):
                prefix = f"{key}_L{level}"
                idx = mask(prefix + "_mask")
                values = saved[prefix + "_labels"]
                if values.shape != (idx.sum(),):
                    raise ValueError(f"Incorrect delta length: {prefix}")
                labels[idx] = values
            if (tensor_hash(state) != row["hierarchy_sha256"]
                    or tensor_hash(state[0]) != row["label_sha256"]):
                raise ValueError(f"Reconstruction failed at {key}")


def local_sizes(opt, before, expanded, replaced=False):
    """Compare groupings at the very same pre-update state and the same region."""
    touched = expanded.nonzero().flatten()
    u = opt._community_closure(before[0], touched)
    rest = u & ~expanded
    b = int(expanded.sum())
    k0 = b + len(torch.unique(before[-1, rest]))
    k_fine = b + len(torch.unique(before[0, rest]))
    if not replaced:
        for level, old in enumerate(before):
            outside = ~(u if level == 0 else opt._community_closure(old, touched))
            if not torch.equal(old[outside], opt.coms[level, outside]):
                raise ValueError("A label outside the frozen update region changed")
    return dict(B=b, U=int(u.sum()), k0=k0, k_fine=k_fine)


def build_result(spec, meta, hierarchy, initial_s, x):
    rows = hierarchy[:spec["L"] or 1]
    return dict(**spec, n=meta["n"], protocol=meta["protocol"],
                stream_sha256=json_hash(meta["batch_sha256"]),
                initial_sha256=tensor_hash(rows[0]), hierarchy_sha256=tensor_hash(rows),
                feature_sha256=tensor_hash(x), feature_columns=None if x is None else x.size(1),
                label_sha256=meta["label_sha256"], init_s=initial_s, rows=[])


def measure(spec, data, hierarchy, initial_s, x, device, output, matched=None):
    """Run the production Optimizer. Only the bootstrap seed changes across repetitions."""
    batches, truth, meta = data
    result = build_result(spec, meta, hierarchy, initial_s, x)
    depth = spec["L"] or 1
    h = hierarchy[:depth]
    local = spec["kind"] in ("local", "periodic")
    interval = spec.get("interval")
    if interval and (depth != 1 or spec["kind"] != "periodic" or spec["detector"] != "leiden"):
        raise ValueError("Periodic checks are defined only for one-level Leiden")
    spectral = spec["detector"] == "s2cag"
    if (matched is not None) != (spec["kind"] == "matched_k"):
        raise ValueError("Matched-k control requires the reference trajectory")
    opt = Optimizer(batches[0], features=x, communities=h.clone(), subcoms_depth=depth,
                    method="s2cag" if spectral else "leidenalg", baseline_iter=10,
                    use_gpu=(device == "cuda"), aggregation_mode="normalized", resolution=1.0,
                    use_coo_quotient=True)
    dev = opt.runtime_device()
    if not torch.equal(opt.coms.cpu(), h) or dev.type != device:
        raise ValueError("Unexpected initial state or compute device")
    opt.synchronize_leiden = dev.type == "cuda"
    frozen = opt.coms[0].clone()
    frozen_nmi = nmi(truth, frozen)
    result["initial_Q"] = modularity(opt.adj, frozen)
    result["initial_NMI"] = frozen_nmi
    result["initial_sizes"] = check_hierarchy(opt.coms)
    arrays = {}
    for step, batch in enumerate(batches[1:], 1):
        before = opt.coms.clone()
        check = bool(interval and step % interval == 0)
        decision = {}
        # Matching the requested k tests only the sensitivity to that number.
        # S2CAG does not use these dummy labels to initialize SVD or rounding.
        labels = before[0]
        if matched is not None:
            requested = matched["rows"][step-1]["requested_k"]
            labels = torch.arange(opt.nodes_num, device=dev) % requested

        sync(dev)
        start = perf_counter()
        touched = opt.update_adj(batch, return_mask=local)
        sync(dev)
        apply_s = perf_counter() - start
        conversion = opt.conversion_time
        calls = opt.local_algorithm_calls
        start = perf_counter()
        if local:
            if check:
                prior = opt.coms[0].clone()
            expanded = opt.neighborhood(opt.runtime_adj(), touched, step=spec["r"])
            opt.run(expanded)
            if check:
                # Both candidates start with the very same pre-update partition.
                # Include the extra detector call, both Q scores and any adoption.
                candidate = opt.local_algorithm(opt.adj, opt.runtime_features(), labels=prior).to(dev)
                q_local = modularity(opt.adj, opt.coms[0])
                q_full = modularity(opt.adj, candidate)
                accepted = q_full > q_local + 1e-12
                if accepted:
                    opt.set_communities(candidate.unsqueeze(0))
                decision = dict(local_Q=q_local, candidate_Q=q_full, accepted=accepted)
        else:
            expanded = None
            new = opt.local_algorithm(opt.runtime_adj(), opt.runtime_features(), labels=labels)
            opt.set_communities(new.unsqueeze(0))
        sync(dev)
        gross = perf_counter() - start
        conversion = opt.conversion_time - conversion
        if not 0 <= conversion < gross or opt.local_algorithm_calls - calls != depth + int(check):
            raise ValueError("Inconsistent timing or number of detector calls")

        if not local:
            # Full recomputation needs no endpoint mask. Derive it for export only.
            touched = torch.zeros(opt.nodes_num, dtype=torch.bool)
            touched[batch.indices().flatten()] = True
        sizes = check_hierarchy(opt.coms)
        if meta["dataset"] == "youtube" and opt.adj._nnz() != 2*(2987624 - 299*step):
            raise ValueError("A YouTube edge was not removed exactly once")
        reported = opt.coms[0]
        row = dict(step=step, batch_sha256=meta["batch_sha256"][step],
                   entries=opt.adj._nnz(), endpoints=int(touched.sum()),
                   apply_s=apply_s, processing_s=gross, conversion_s=conversion,
                   time_s=gross-conversion, Q=modularity(opt.adj, reported),
                   frozen_Q=modularity(opt.adj, frozen), frozen_NMI=frozen_nmi,
                   NMI=nmi(truth, reported), groups=sizes[0], sizes=sizes,
                   distinct_levels=len(set(sizes)), label_sha256=tensor_hash(reported),
                   hierarchy_sha256=tensor_hash(opt.coms), **decision)
        if local:
            row.update(local_sizes(opt, before, expanded, decision.get("accepted", False)))
        if spectral:
            row["requested_k"] = row["k0"] if local else int(torch.unique(labels).numel())
        store_transition(arrays, step, before, opt.coms, touched, expanded)
        result["rows"].append(row)
        if step <= 10 or step % 25 == 0:
            print(f"  {step}/{meta['updates']} Q={row['Q']:.7f} T={row['time_s']:.3f}s", flush=True)

    if len(result["rows"]) != meta["updates"]:
        raise ValueError("Missing updates")
    np.savez_compressed(output / "changes.npz", **arrays)
    verify_transitions(output / "changes.npz", h, result["rows"])
    result["changes_sha256"] = digest(output / "changes.npz")
    write_json(output / "run.json", result)
    return result


def warm_up(spectral, device):
    """Load the numerical backend and exercise the same untimed path on a small ring."""
    idx = torch.arange(12)
    edges = torch.stack([idx, (idx+1) % len(idx)])
    a = torch.sparse_coo_tensor(edges, torch.ones(len(idx)), (12,12)).coalesce()
    a = (a + a.t()).coalesce()
    leidenalg_partition(a)
    if spectral:
        from baselines import s2cag  # import before starting any timers
    x = torch.randn((12, 8), generator=torch.Generator().manual_seed(42)) if spectral else None
    opt = Optimizer(a, features=x, subcoms_depth=2, use_coo_quotient=True,
                    method="s2cag" if spectral else "leidenalg", use_gpu=device == "cuda")
    b = opt.neighborhood(opt.adj, (idx == 0).to(opt.device), step=1)
    opt.run(b)
    sync(opt.device)
