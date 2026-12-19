"""Run every universe of a specification on one recording.

The tree is walked depth first. A step shared by several universes is
computed once; the data are copied only where the tree branches, so memory
stays at about (number of forks on the path) x (size of the data).

Outputs (in ``out_dir``):

``scores.tsv``      one row per universe x analysis x condition x channels x window x score
``evokeds-ave.fif`` condition averages (comment ``<universe>/<condition key>``): every universe for the
                    conditions of cluster analyses, the default (or first) universe for all conditions
``trials.tsv``      trials per universe and condition
``leaves.tsv``      per universe: status, epochs kept, data hash, identical-data group
``steps.tsv``       per computed tree node: fork path, op, summary (bad channels, ICA components, ...), seconds
``universes.tsv``   the universe table
``subject.json``    subject id, specification hash, condition keys, software versions
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import warnings
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .errors import MultiverseError
from .measures import (all_condition_regexes, check_channels, check_conditions_against_events,
                       condition_key, measure_universe)
from .ops import Context, State
from .spec import Fork, Spec, Step, viable_prefixes


def _data_hash(epochs) -> str:
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(epochs.get_data(picks="eeg"), dtype=np.float32).tobytes())
    h.update(np.asarray(epochs.events[:, 0]).tobytes())
    return h.hexdigest()[:16]


def run_subject(spec: Spec, raw, subject: str, out_dir: str, n_jobs: int = 1,
                log: Optional[Callable[[str], None]] = print) -> dict:
    """Run all universes on ``raw`` (an MNE Raw, loaded) and write the outputs to ``out_dir``.

    ``raw`` is consumed: the steps before the first fork modify it in place.
    """
    log = log or (lambda m: None)
    os.makedirs(out_dir, exist_ok=True)
    ctx = Context(seed=spec.seed, n_jobs=n_jobs)
    names = spec.fork_names
    viable = viable_prefixes(spec)
    by_assignment = {tuple(u.assignment[n] for n in names): u for u in spec.universes}
    record_errors = spec.params["on_universe_error"] == "record"

    score_rows, evokeds, trial_rows, leaf_rows, step_rows = [], [], [], [], []
    checked = {"done": False}
    t_start = time.time()

    def fail_prefix(prefix, message):
        for vals, u in by_assignment.items():
            if vals[: len(prefix)] == tuple(prefix):
                leaf_rows.append({"universe": u.uid, "status": "failed", "error": message,
                                  "n_epochs": np.nan, "data_hash": ""})

    def apply_ops(state, ops, prefix, fork_name, option):
        for op, params in ops:
            t0 = time.time()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    summary = op.func(state, params, ctx)
                if state.epochs is not None and len(state.epochs) == 0:
                    raise MultiverseError("no epoch left (every epoch was dropped).")
            except Exception as e:  # add the tree position, then fail or record
                where = " | ".join(f"{n}={v}" for n, v in zip(names, prefix)) or "(before the first fork)"
                msg = f"op '{op.name}' failed at [{where}]: {type(e).__name__}: {e}"
                if record_errors:
                    log(f"WARNING: {msg}")
                    return msg
                raise MultiverseError(msg) from e
            path = " | ".join(f"{n}={v}" for n, v in zip(names, prefix))
            msgs = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
            for m in msgs:
                log(f"WARNING: op '{op.name}' at [{path or '(before the first fork)'}]: {m}")
            step_rows.append({
                "path": path, "fork": fork_name or "", "option": option or "", "op": op.name,
                "summary": json.dumps(summary, default=str), "seconds": round(time.time() - t0, 2),
                "warnings": " || ".join(msgs),
            })
        return None

    def leaf(state, prefix):
        u = by_assignment[tuple(prefix)]
        if state.epochs is None:
            raise MultiverseError(f"universe {u.uid} ended without epochs.")
        if not checked["done"]:
            check_conditions_against_events(spec, state.event_names or list(state.epochs.event_id))
            check_channels(spec, state.epochs.ch_names)
            checked["done"] = True
        bads = list(state.epochs.info["bads"])
        rows, evs, counts = measure_universe(spec, u.uid, state.epochs)
        score_rows.extend(rows)
        # keep what the group step reads: every universe for cluster tests, the reference universe for figures
        evokeds.extend(ev for key, ev in evs.items() if u.uid == ref_uid or key in cluster_keys)
        for key, n in counts.items():
            trial_rows.append({"universe": u.uid, "condition_key": key, "n_trials": n})
        leaf_rows.append({"universe": u.uid, "status": "ok", "error": "", "n_epochs": len(state.epochs),
                          "data_hash": _data_hash(state.epochs), "bads_left": ",".join(bads)})
        log(f"universe {u.uid} done ({len(leaf_rows)}/{len(spec.universes)}, "
            f"{(time.time() - t_start) / 60:.1f} min)")

    def walk(i, state, prefix):
        if i == len(spec.nodes):
            leaf(state, prefix)
            return
        node = spec.nodes[i]
        if isinstance(node, Step):
            err = apply_ops(state, node.ops, prefix, None, None)
            if err:
                fail_prefix(prefix, err)
                return
            walk(i + 1, state, prefix)
            return
        opts = [o for o in node.options if tuple(prefix + [o]) in viable]
        for j, o in enumerate(opts):
            st = state if j == len(opts) - 1 else state.copy()
            err = apply_ops(st, node.options[o], prefix + [o], node.name, o)
            if err:
                fail_prefix(prefix + [o], err)
                continue
            walk(i + 1, st, prefix + [o])

    ref_uid = spec.default_uid or spec.universes[0].uid
    cluster_keys = {condition_key(rx) for a in spec.analyses.values() if a.cluster
                    for conds in a.conditions.values() for rx in conds.values()}
    log(f"subject {subject}: {len(spec.universes)} universes, {len(spec.forks)} forks")
    walk(0, State(raw=raw), [])

    # identical data across universes (informative at subject level; checked across subjects by the group step)
    leaves = pd.DataFrame(leaf_rows).set_index("universe").reindex([u.uid for u in spec.universes]).reset_index()
    groups = {}
    for h in leaves.loc[leaves.status == "ok", "data_hash"]:
        groups.setdefault(h, len(groups) + 1)
    dup = leaves.data_hash.map(leaves.data_hash.value_counts())
    leaves["identical_group"] = [groups[h] if (s == "ok" and d > 1) else 0
                                 for h, s, d in zip(leaves.data_hash, leaves.status, dup)]
    n_failed = int((leaves.status != "ok").sum())
    if n_failed == len(leaves):
        raise MultiverseError(f"subject {subject}: every universe failed; first error: {leaves.error.iloc[0]}")

    import mne
    pd.DataFrame(score_rows).to_csv(os.path.join(out_dir, "scores.tsv"), sep="\t", index=False)
    pd.DataFrame(trial_rows).to_csv(os.path.join(out_dir, "trials.tsv"), sep="\t", index=False)
    leaves.to_csv(os.path.join(out_dir, "leaves.tsv"), sep="\t", index=False)
    pd.DataFrame(step_rows).to_csv(os.path.join(out_dir, "steps.tsv"), sep="\t", index=False)
    spec.universes_table().to_csv(os.path.join(out_dir, "universes.tsv"), sep="\t", index=False)
    if evokeds:
        mne.write_evokeds(os.path.join(out_dir, "evokeds-ave.fif"), evokeds, overwrite=True, verbose="error")
    meta = {
        "subject": subject,
        "spec_hash": spec.hash,
        "spec_name": spec.params["name"],
        "n_universes": len(spec.universes),
        "n_failed": n_failed,
        "n_steps_with_warnings": int(sum(bool(r["warnings"]) for r in step_rows)),
        "condition_keys": all_condition_regexes(spec),
        "minutes": round((time.time() - t_start) / 60, 2),
        "versions": {"mne": mne.__version__, "numpy": np.__version__},
    }
    with open(os.path.join(out_dir, "subject.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return {"leaves": leaves, "steps": pd.DataFrame(step_rows), "meta": meta,
            "n_identical": int((leaves.identical_group > 0).sum())}
