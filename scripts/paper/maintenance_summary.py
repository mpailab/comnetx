"""Derive paired statistics from completed maintenance runs, including partial campaigns.

Quality differences always subtract the named control. Speedups divide its
time by local time. Only local runs can enter a depth/radius frontier.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


PANEL = ("dataset", "protocol", "detector", "features", "seed")
IDENTITY = ("id", *PANEL, "kind", "init", "L", "r", "n", "initial_sha256", "stream_sha256")
SCORES = ("Q", "NMI", "frozen_Q", "frozen_NMI", "groups", "label_sha256")
TIMERS = ("time_s", "processing_s", "conversion_s", "apply_s")
SIZES = ("B", "U", "k0", "k_fine", "distinct_levels")
FRACTIONS = ("U_fraction", "k0_fraction")
DIFFERENCES = ("delta_Q_frozen", "delta_NMI_frozen", "delta_Q", "delta_NMI",
               "delta_Q_matched_k", "delta_NMI_matched_k")
STEP_FIELDS = (*IDENTITY, "interval", "step", *SCORES, "requested_k", *TIMERS, *SIZES, *FRACTIONS,
               "local_Q", "candidate_Q", "accepted",
               "full_id", "matched_k_id", *DIFFERENCES)
RUN_FIELDS = (*IDENTITY, "interval", "checks", "adoptions", "updates", *SCORES,
              "first_requested_k", "final_requested_k",
              "init_s", *TIMERS, "processing_with_apply_s", "full_id", "matched_k_id",
              *DIFFERENCES, "mean_Q", "mean_NMI", "mean_delta_Q", "mean_abs_Q_gap",
              "max_Q_loss", "max_abs_Q_gap", "speedup_vs_full",
              "speedup_with_conversion", "speedup_with_apply",
              *("mean_" + key for key in SIZES + FRACTIONS), "steps_fewer_atoms")
GRID = {(depth, radius) for depth in range(1, 5) for radius in range(3)}


def _family(run):
    # The standard and multiscale hierarchies share the reported initial
    # partition. Recursive refinement changes that partition for every L.
    return "recursive" if run["init"] == "recursive" else "standard"


def _validate(run):
    name = run["id"]
    local = run["kind"] in ("local", "periodic")
    periodic = run["kind"] == "periodic"
    interval = run.get("interval")
    if (periodic and (interval not in (25, 100) or run["L"] != 1 or run["r"] != 1
                      or run["detector"] != "leiden" or run["init"] != "standard")
            or not periodic and interval is not None):
        raise ValueError(f"{name}: invalid periodic settings")
    if (not run["rows"] or run["init"] not in ("standard", "multiscale", "recursive")
            or run["kind"] not in ("full", "local", "periodic", "matched_k")
            or (local and (run["L"], run["r"]) not in GRID)
            or (not local and (run["L"], run["r"]) != (None, None))
            or (run["init"] == "multiscale" and (not local or run["L"] == 1))
            or (run["kind"] == "matched_k" and
                (run["init"] != "standard" or run["detector"] != "s2cag"))):
        raise ValueError(f"{name}: invalid settings or missing updates")
    if not math.isfinite(run["init_s"]) or run["init_s"] < 0:
        raise ValueError(f"{name}: invalid initialization time")
    for step, row in enumerate(run["rows"], 1):
        if periodic and step % interval == 0:
            q, candidate = row["local_Q"], row["candidate_Q"]
            if (not -1 <= q <= 1 or not -1 <= candidate <= 1
                    or row["accepted"] != (candidate > q + 1e-12)
                    or not math.isclose(row["Q"], max(q, candidate), abs_tol=1e-10)):
                raise ValueError(f"{name}: invalid decision at {step}")
        elif "accepted" in row:
            raise ValueError(f"{name}: unexpected check at {step}")
        if run["detector"] == "s2cag" and not 1 <= row.get("requested_k", 0) <= run["n"]:
            raise ValueError(f"{name}: invalid requested_k at {step}")
        if (row["step"] != step or not 1 <= row["groups"] <= run["n"]
                or not all(-1.00001 <= row[k] <= 1.00001 for k in ("Q", "frozen_Q"))
                or any(row[k] is not None and not 0 <= row[k] <= 1.00001
                       for k in ("NMI", "frozen_NMI"))
                or (row["NMI"] is None) != (row["frozen_NMI"] is None)):
            raise ValueError(f"{name}: invalid scores or step number at {step}")
        if (any(not math.isfinite(row[k]) or row[k] < 0 for k in TIMERS)
                or row["time_s"] <= 0
                or not math.isclose(row["processing_s"], row["time_s"] + row["conversion_s"],
                                    abs_tol=1e-8)):
            raise ValueError(f"{name}: inconsistent timers at {step}")
        if local and (not 0 <= row["B"] <= row["k0"] <= row["k_fine"] <= row["U"] <= run["n"]
                      or not 1 <= row["distinct_levels"] <= run["L"]):
            raise ValueError(f"{name}: inconsistent region or hierarchy sizes at {step}")


def _check_pair(a, b):
    """Detect mismatched streams or initial states even if the full run is pending."""
    for key in ("n", "stream_sha256", "initial_sha256"):
        if not a[key] or a[key] != b[key]:
            raise ValueError(f"{a['id']} and {b['id']}: different {key}")
    for key in ("feature_sha256", "label_sha256"):
        if a.get(key) != b.get(key):
            raise ValueError(f"{a['id']} and {b['id']}: different {key}")
    if len(a["rows"]) != len(b["rows"]):
        raise ValueError(f"{a['id']} and {b['id']}: different update counts")
    for x, y in zip(a["rows"], b["rows"]):
        for key in ("frozen_Q", "frozen_NMI"):
            if x[key] != y[key] and (x[key] is None or y[key] is None
                                     or not math.isclose(x[key], y[key], abs_tol=1e-5)):
                raise ValueError(f"{a['id']} and {b['id']}: different {key} at {x['step']}")


def _step(run, row, full, matched):
    record = {k: run[k] for k in IDENTITY}
    record.update({k: row[k] for k in ("step", *SCORES, *TIMERS)})
    record["requested_k"] = row.get("requested_k")
    record["interval"] = run.get("interval")
    if "accepted" in row:
        record.update({key: row[key] for key in ("local_Q", "candidate_Q", "accepted")})
    if run["kind"] in ("local", "periodic"):
        record.update({k: row[k] for k in SIZES})
        record.update(U_fraction=row["U"] / run["n"], k0_fraction=row["k0"] / run["n"])
    for score in ("Q", "NMI"):
        if row[score] is not None:
            record[f"delta_{score}_frozen"] = row[score] - row[f"frozen_{score}"]
    for ref, suffix in ((full, ""), (matched, "_matched_k")):
        if ref is None:
            continue
        record[ref["kind"] + "_id"] = ref["id"]
        control = ref["rows"][row["step"] - 1]
        if ref is matched and row["requested_k"] != control["requested_k"]:
            raise ValueError(f"{run['id']} and {ref['id']}: different requested_k at {row['step']}")
        for score in ("Q", "NMI"):
            if row[score] is not None:
                record[f"delta_{score}{suffix}"] = row[score] - control[score]
    return record


def _summarize_run(run, steps, full):
    last = steps[-1]
    fields = (*IDENTITY, *SCORES, *DIFFERENCES, "full_id", "matched_k_id")
    total = {k: last.get(k) for k in fields}
    total.update(updates=len(steps), init_s=run["init_s"],
                 first_requested_k=steps[0]["requested_k"], final_requested_k=last["requested_k"])
    total.update({k: math.fsum(s[k] for s in steps) for k in TIMERS})
    total["mean_Q"] = mean(s["Q"] for s in steps)
    if all(s["NMI"] is not None for s in steps):
        total["mean_NMI"] = mean(s["NMI"] for s in steps)
    total["processing_with_apply_s"] = total["processing_s"] + total["apply_s"]
    if run["kind"] == "periodic":
        total.update(interval=run["interval"], checks=sum("accepted" in s for s in steps),
                     adoptions=sum(s.get("accepted", False) for s in steps))
    if run["kind"] in ("local", "periodic"):
        for key in SIZES + FRACTIONS:
            total["mean_" + key] = mean(s[key] for s in steps)
        total["steps_fewer_atoms"] = sum(s["k0"] < s["k_fine"] for s in steps)
    if full is not None:
        # Ratios of summed costs, never averages of individual batch ratios.
        net, gross, apply = (math.fsum(s[k] for s in full["rows"])
                             for k in ("time_s", "processing_s", "apply_s"))
        total.update(mean_delta_Q=mean(s["delta_Q"] for s in steps),
                     mean_abs_Q_gap=mean(abs(s["delta_Q"]) for s in steps),
                     max_Q_loss=max(0.0, -min(s["delta_Q"] for s in steps)),
                     max_abs_Q_gap=max(abs(s["delta_Q"]) for s in steps),
                     speedup_vs_full=net / total["time_s"],
                     speedup_with_conversion=gross / total["processing_s"],
                     speedup_with_apply=(gross + apply) / total["processing_with_apply_s"])
    return total


def _on_front(point, grid, timer):
    # Equal coordinates leave both points on the frontier.
    return int(not any(p["Q"] >= point["Q"] and p[timer] <= point[timer]
                       and (p["Q"] > point["Q"] or p[timer] < point[timer]) for p in grid))


def _frontiers(totals):
    grids = defaultdict(dict)
    for row in totals:
        if row["kind"] == "local":
            grids[row["init"]][row["L"], row["r"]] = row
    for mode, points in grids.items():
        if mode == "multiscale":
            # Reuse each shared L=1 trajectory without duplicating results.csv.
            points.update({k: v for k, v in grids.get("standard", {}).items() if k[0] == 1})
        if points.keys() != GRID:
            continue
        for point in points.values():
            net = _on_front(point, points.values(), "time_s")
            gross = _on_front(point, points.values(), "processing_s")
            if net or gross:
                yield dict(point, grid_init=mode, pareto_Q_time=net, pareto_Q_processing=gross)


def _write(path, fields, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(folder: Path, results: list[dict]):
    """Write three CSV tables. Missing controls leave their comparisons blank."""
    panels = defaultdict(dict)
    seen = set()
    for run in sorted(results, key=lambda item: item["id"]):
        _validate(run)
        panel = panels[tuple(run[k] for k in PANEL)]
        key = run["kind"], run["init"], run["L"], run["r"], run.get("interval")
        if run["id"] in seen or key in panel:
            raise ValueError(f"Duplicate result or settings: {run['id']}")
        seen.add(run["id"])
        panel[key] = run

    totals, steps, fronts = [], [], []
    for panel in panels.values():
        references, grouped = {}, []
        for run in panel.values():
            family = _family(run)
            _check_pair(references.setdefault(family, run), run)
            full = matched = None
            if run["kind"] in ("local", "periodic"):
                full = panel.get(("full", family, None, None, None))
                if (run["init"], run["L"], run["r"]) == ("standard", 3, 1):
                    matched = panel.get(("matched_k", "standard", None, None, None))
            rows = [_step(run, row, full, matched) for row in run["rows"]]
            steps.extend(rows)
            grouped.append(_summarize_run(run, rows, full))
        totals.extend(grouped)
        fronts.extend(_frontiers(grouped))

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / "results.csv", RUN_FIELDS, totals)
    _write(folder / "steps.csv", STEP_FIELDS, steps)
    _write(folder / "pareto.csv", ("grid_init", "pareto_Q_time", "pareto_Q_processing",
                                   *RUN_FIELDS), fronts)
    return totals
