"""Topology-only 999:10 and 9:500 inputs for the maintenance experiment.

Keep the record order and ID convention of src/datasets.py. Construct each
snapshot directly to avoid loading node features or stacking a second copy
of the million-vertex graphs. No timing interval includes input preparation.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .revision_growth import GRAPHS
    from .run_s2cag_pairs import digest
else:
    from revision_growth import GRAPHS
    from run_s2cag_pairs import digest


ROOT = Path(__file__).resolve().parents[2]
OFFLINE = ROOT / "output/revision-inputs"
DATASETS = tuple(GRAPHS)
LARGE = ("arxivlarge-sym", "hyves", "dblp_coauthor")
LONG = "pubmed-long"
# Locations from the paired server campaign. Only used for absent keys.
MSU = {"dyn_attr": "dynamic_attr_datasets", "tgc": "4TGC/data_npy",
       "konect": "dynamic_konect_project_datasets"}
DEFAULT_CONFIG = Path("datasets-info/paths/msu270.json")


def _format(name):
    if name == LONG:
        return "dyn_attr"
    if name not in DATASETS + LARGE:
        raise ValueError(f"Unknown maintenance graph: {name}")
    if name.startswith("dyn_"):
        return "dyn_attr"
    return "konect" if name in ("hyves", "dblp_coauthor") else "tgc"


def _files(name, folder):
    if name == LONG:
        return [folder / "dyn_pubmed" / f"{p}_pubmed-10_batches.npz" for p in ("dynamic", "feat")]
    graph = name.removesuffix("-sym")
    base = folder / graph
    kind = _format(name)
    if kind == "dyn_attr":
        return [base / f"{part}_{graph[4:]}-1000_batches.npz" for part in ("dynamic", "feat")]
    if kind == "konect":
        return [base / f"out.{graph}.1000_batches"]
    label = base / f"{graph}_label.npy"
    paths = [base / f"{graph}_coo_adj-1000_batches.joblib"]
    if name != "arxivlarge-sym" or label.is_file():
        paths.append(label)
    return paths


def input_files(name, paths_config):
    """Select a complete input from a single root. Never splice two sources."""
    kind = _format(name)
    config = Path(paths_config)
    paths = {} if config == DEFAULT_CONFIG and not config.exists() else json.loads(config.read_text())
    directory = paths.get("dynamic", {}).get(kind) or paths.get("static", {}).get(kind)
    if not directory and config.name == "msu270.json":
        directory = Path("/scratch/pr0201/datasets") / MSU[kind]
    offline = _files(name, OFFLINE)
    if not directory:
        return offline
    original = _files(name, Path(directory))
    if not all(p.is_file() for p in original) and all(p.is_file() for p in offline):
        return offline
    return original


def missing_inputs(name, paths_config):
    """Check availability from a login node without reading graph files."""
    if Path(paths_config) != DEFAULT_CONFIG and not Path(paths_config).is_file():
        return [str(paths_config)]
    return [str(path) for path in input_files(name, paths_config) if not path.is_file()]


def _records(name, files):
    """Return (source, destination, weight, bin, labels) in the saved order."""
    import numpy as np

    kind = _format(name)
    if kind == "dyn_attr":
        with np.load(files[0], allow_pickle=False) as graph, np.load(files[1], allow_pickle=False) as features:
            return (*graph["indices"], graph["values"], graph["batch_indices"], features["labels"])
    if kind == "tgc":
        import joblib
        graph = joblib.load(files[0])
        t, u, v = graph["indices"]
        labels = np.load(files[1], allow_pickle=False) if len(files) > 1 else None
        return u, v, graph["values"], t, labels
    # KONECT's prepared files contain a header and four integer columns.
    # Some writers include the header itself in the line count.
    with files[0].open() as source:
        declared = int(source.readline().split()[1])
        u, v, w, t = np.loadtxt(source, dtype=np.int64, unpack=True, ndmin=2)
    if declared not in (len(t), len(t) + 1):
        raise ValueError(f"{name}: header says {declared}, read {len(t)} records")
    return u, v, w, t, None


def _hash(tensor):
    """Same shape, dtype, index and value byte order as run_s2cag_pairs."""
    if tensor is None:
        return None
    h = sha256((str(tuple(tensor.shape)) + str(tensor.dtype)).encode())
    for x in (tensor.indices(), tensor.values()) if tensor.is_sparse else (tensor,):
        h.update(memoryview(x.contiguous().numpy()).cast("B"))
    return h.hexdigest()


def _build(name, records, n, expected_mass, classes):
    import numpy as np
    import torch

    u, v, w, t, labels = records
    if not (len(u) == len(v) == len(w) == len(t)) or not len(t):
        raise ValueError(f"{name}: missing or inconsistent edge data")
    if not all(np.issubdtype(a.dtype, np.integer) for a in (u, v, t)):
        raise ValueError(f"{name}: expected integer vertex and bin indices")
    first = int(min(u.min(), v.min()))
    last = int(max(u.max(), v.max()))
    # Match Dataset.get_dynamic_adj: translate both endpoint arrays by their
    # common minimum, preserving ID gaps and the ordering of label entries.
    if first < 0 or last - first + 1 != n:
        raise ValueError(f"{name}: vertex IDs span {first}..{last}, expected {n} vertices")
    base = int(t.min())
    # Dataset._save_konect writes bins numbered 1..1000. Including bin 1000
    # in that case is essential. A mixed or incomplete range is ambiguous.
    p, q = (9, 500) if name == LONG else (999, 10)
    if (base != 0 and not (base == 1 and _format(name) == "konect")) or t.max() != base + p:
        raise ValueError(f"{name}: invalid {p+1}-bin range {base}..{t.max()}")
    if not np.isfinite(w).all() or w.min() <= 0:
        raise ValueError(f"{name}: nonpositive or nonfinite insertion weight")
    mass = float(w.sum(dtype=np.float64))
    # TGC can coalesce repeated coordinates. KONECT's DBLP weights count
    # collaborations, while the catalog can count the records themselves.
    if mass != expected_mass and not (name == "dblp_coauthor" and len(t) == expected_mass):
        raise ValueError(f"{name}: unexpected record count or edge mass ({len(t)}, {mass})")

    truth = None
    observed_classes = None
    status = "missing" if name == "arxivlarge-sym" else "unlabeled"
    if labels is not None:
        labels = np.asarray(labels)
        if len(labels) != n:
            labels = labels[first:last + 1]
        if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{name}: invalid label array")
        values = np.unique(labels)
        if name == "arxivlarge-sym" and len(values) == 1 and values[0] in (0, -1):
            # src/download.py can save either sentinel without any annotations.
            status = f"placeholder_{values[0]}"
        else:
            observed_classes = len(values)
            if observed_classes < 2 or (classes is not None and classes != observed_classes):
                raise ValueError(f"{name}: found {observed_classes} reference classes")
            truth = torch.as_tensor(labels, dtype=torch.long)
            status = "available"
    elif name in DATASETS or name == LONG:
        raise ValueError(f"{name}: missing class labels")

    # Split the last bin *before* symmetrizing. Reciprocal records may
    # belong to different batches. Earlier bins form one initial snapshot.
    def adjacency(selection):
        indices = np.stack((u[selection], v[selection]))
        indices -= first
        values = torch.as_tensor(w[selection], dtype=torch.float32)
        a = torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()
        return (a + a.t()).coalesce()

    tail = np.flatnonzero(t == base + p)
    parts = [part for part in np.array_split(tail, q) if part.size]
    if len(parts) != (8 if name == "dyn_citeseer" else q):
        raise ValueError(f"{name}: unexpected number of nonempty updates: {len(parts)}")
    batches = [adjacency(t < base + p)]
    batches.extend(adjacency(part) for part in parts)
    weights = [a.values().sum(dtype=torch.float64).item() for a in batches]
    if min(weights) <= 0 or sum(weights) != 2 * mass:
        raise ValueError(f"{name}: symmetrization did not preserve total input weight")
    meta = dict(dataset=name, protocol=f"{p}:{q}", n=n, updates=len(parts),
                classes=observed_classes, label_sha256=_hash(truth),
                label_status=status,
                vertex_offset=first, bin_offset=base, source_weight=mass,
                records=[len(t) - len(tail)] + list(map(len, parts)),
                batch_sha256=[_hash(a) for a in batches])
    return batches, truth, meta


def load_stream(name, paths_config):
    """Return [initial adjacency, nonempty increments...], labels and provenance."""
    files = input_files(name, paths_config)
    if name in GRAPHS or name == LONG:
        n, mass, classes = GRAPHS["dyn_pubmed" if name == LONG else name]
    else:
        info = ROOT / "datasets-info/json" / f"{_format(name)}.json"
        graph = json.loads(info.read_text())[name.removesuffix("-sym")]
        n, mass, classes = graph["n"], graph["m"], None
    inputs = {str(p.resolve()): digest(p) for p in files}
    batches, truth, meta = _build(name, _records(name, files), n, mass, classes)
    meta["inputs"] = inputs
    return batches, truth, meta
